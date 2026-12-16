import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone
from . import __version__
from .agent import solve
from .prompts import build_system_prompt
from .data import load, save, packets, digest
from .executor import DockerExecutor, LANGUAGES
from .provider import ChatProvider
from .web import TavilyWeb, enabled as web_enabled, validate_config as validate_web_config


def validate_config(config):
    if not {"provider", "agent", "executor"} <= set(config) or set(config) - {"provider", "agent", "executor", "web", "input", "knowledge", "knowledge_provider"}:
        raise ValueError("Config requires provider, agent, executor and optional web sections")
    validate_web_config(config.get("web", {}))
    if 'knowledge_provider' in config:
        validate_config({'provider':config['knowledge_provider'],'agent':{'max_tool_calls':0},'executor':{}})
    if 'knowledge' in config or config.get('web',{}).get('search_policy')=='knowledge':
        from .knowledge import validate_settings
        settings=validate_settings(config.get('knowledge',{}))
        if config.get('web',{}).get('search_policy')=='knowledge' and (not web_enabled(config['web']) or settings['max_topics']>config['web'].get('max_calls',4)):
            raise ValueError('Knowledge topic budget must fit the enabled search budget')
    if set(config.get("input", {})) - {"mode", "layout"} or config.get("input", {}).get("mode", "images") not in ("images", "text", "images_verified_text") or config.get("input", {}).get("layout", "metadata") not in ("metadata", "readable"):
        raise ValueError("Invalid input mode/layout")
    if config.get("input", {}).get("mode") == "text" and config.get("input", {}).get("layout") != "readable":
        raise ValueError("Text input requires readable layout")
    provider, agent, executor = config["provider"], config["agent"], config["executor"]
    if set(agent) - {"protocol", "max_tool_calls", "max_turns", "max_images", "context_budget", "max_protocol_errors",
                     "image_token_estimate", "batch_timeout_seconds"}:
        raise ValueError("Unknown agent setting")
    if set(executor) - {"image", "timeout_seconds", "max_output_bytes"}:
        raise ValueError("Unknown executor setting")
    if not isinstance(provider.get("model"), str) or not provider["model"]:
        raise ValueError("Set provider.model to an exact deployed model ID")
    if "json_mode_on_repair" in provider and type(provider["json_mode_on_repair"]) is not bool:
        raise ValueError("json_mode_on_repair must be boolean")
    if "chat_template_kwargs" in provider and (not isinstance(provider["chat_template_kwargs"], dict) or set(provider["chat_template_kwargs"]) - {"enable_thinking"} or any(type(v) is not bool for v in provider["chat_template_kwargs"].values())):
        raise ValueError("Only boolean enable_thinking template option is supported")
    if set(provider) - {"base_url", "model", "api_key_env", "temperature", "max_tokens", "timeout_seconds", "context_window", "json_mode_on_repair", "chat_template_kwargs",
                         "node_timeout_seconds", "first_data_timeout_seconds", "stream_idle_timeout_seconds", "node_output_tokens",
                         "image_token_reserve", "chat_template_token_reserve", "context_safety_tokens", "output_token_multiplier"}:
        raise ValueError("Unknown provider setting (keys must be stored in environment, not config)")
    from .budget import positive_int
    from .stream_transport import seconds
    for key in ['image_token_reserve','chat_template_token_reserve','context_safety_tokens','output_token_multiplier']:
        if key in provider:positive_int(provider[key],key)
    for key,default in [('node_timeout_seconds',900),('first_data_timeout_seconds',600),('stream_idle_timeout_seconds',120)]:
        seconds(provider,key,default)
    limits=provider.get('node_output_tokens',{})
    if not isinstance(limits,dict):raise ValueError('node_output_tokens must be an object')
    for key,value in limits.items():
        if not isinstance(key,str) or not key.strip():raise ValueError('node_output_tokens requires nonempty node names')
        positive_int(value,'node_output_tokens.'+key)
    if agent.get("protocol", "json") not in ("json", "native"):
        raise ValueError("agent.protocol must be json or native")
    for section, key, default in [(agent, "max_tool_calls", 8), (agent, "max_turns", 12),
                                  (agent, "max_protocol_errors", 2),
                                  (agent, "max_images", 8), (agent, "context_budget", 32000),
                                  (agent, "image_token_estimate", 4096), (provider, "max_tokens", 4096),
                                  (executor, "max_output_bytes", 16000)]:
        value = section.get(key, default)
        if key == "max_tokens" and value == "auto":
            if type(provider.get("context_window")) is not int or provider["context_window"] < 1024:
                raise ValueError("auto max_tokens requires a verified context_window")
            continue
        if type(value) is not int or value < (0 if key in ("max_tool_calls", "max_protocol_errors") else 1):
            raise ValueError("Invalid integer budget: " + key)
    for section, key, default in [(agent, "batch_timeout_seconds", 300),
                                  (provider, "timeout_seconds", 120), (executor, "timeout_seconds", 15)]:
        value = section.get(key, default)
        if type(value) not in (int, float) or not 0 < value <= 86400:
            raise ValueError("Invalid timeout: " + key)
    return config


def run(config, dataset, output, provider=None, executor=None, demo=False, web=None, search_plans=None, knowledge_pack=None):
    config = validate_config(config)
    batches = packets(dataset)
    knowledge_record=load(knowledge_pack) if knowledge_pack is not None else None
    use_knowledge=config.get('web',{}).get('search_policy')=='knowledge'
    if use_knowledge:
        if search_plans is not None or knowledge_record is None or knowledge_record.get('input_sha256')!=digest(batches) or set(knowledge_record.get('batches',{}))!={b['group'] for b in batches}:
            raise ValueError('Knowledge mode requires a complete prepared pack for these exact input packets')
        for b in batches:
            if knowledge_record['batches'][b['group']].get('question_packet_sha256')!=digest(b):raise ValueError('Knowledge packet hash mismatch')
    elif knowledge_record is not None:raise ValueError('Enable knowledge search policy to use a knowledge pack')
    plan_record = load(search_plans) if search_plans is not None else None
    if plan_record is not None and config.get("web",{}).get("content_processing")=="compact":
        raise ValueError("Compact old-search profile does not use model-generated query plans")
    if plan_record is not None:
        if plan_record.get("input_sha256") != digest(batches) or set(plan_record.get("plans", {})) != {b["group"] for b in batches}:
            raise ValueError("Search plans must match the exact input packets and groups")
        for batch in batches:
            batch["search_query"] = plan_record["plans"][batch["group"]]["query"]
    if not demo:
        provider = provider or ChatProvider(config["provider"])
        if config["agent"].get("max_tool_calls", 8):
            executor = executor or DockerExecutor(config["executor"])
        if web_enabled(config.get("web", {})) and not use_knowledge:
            web = web or TavilyWeb(config["web"])
    elif web_enabled(config.get("web", {})) and web is None and not use_knowledge:
        raise ValueError("Demo web tools require an explicitly supplied simulated adapter")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "harness_version": __version__, "demo": demo,
                "strategy_id": (("code-search-v3" if config.get("web", {}).get("content_processing")=="relevant" and plan_record is not None else "code-search-v2") if web_enabled(config.get("web", {})) else "code-v2") if config["agent"].get("max_tool_calls", 8) else "agent-no-code-v2",
                "query_plans_sha256": digest(plan_record) if plan_record is not None else None,
                "started_at": datetime.now(timezone.utc).isoformat(), "config": config,
                "input_sha256": digest(batches), "config_sha256": digest(config),
                "runtime_image_id": getattr(executor, "image_id", None),
                "protocol": config["agent"].get("protocol", "json"), "batches": []}
    manifest["code_sha256"] = {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in Path(__file__).parent.rglob("*.py")}
    if config.get("web",{}).get("content_processing")=="compact" and web_enabled(config.get("web",{})):
        manifest["strategy_id"]="code-search-v2-compact" if config["agent"].get("max_tool_calls",8) else "search-v2-compact"
    if use_knowledge:
        manifest['strategy_id']='code-search-knowledge-v1' if config['agent'].get('max_tool_calls',8) else 'knowledge-only-v1'
        manifest['knowledge_pack_sha256']=digest(knowledge_record)
        manifest['preparation_calls']={key:sum(x['tool_output']['preparation_calls'][key] for x in knowledge_record['batches'].values()) for key in ['planner','reviewer','web_search']}
    save(output / "manifest.json", manifest)
    all_answers = {}
    for index, batch in enumerate(batches, 1):
        folder = output / ("batch_%03d" % index)
        folder.mkdir()
        save(folder / "question_packet.json", batch)
        (folder / "system_prompt.txt").write_text(build_system_prompt(batch, config), encoding="utf-8")
        with (folder / "events.jsonl").open("x", encoding="utf-8") as events:
            def emit(event):
                events.write(json.dumps(event, ensure_ascii=False) + "\n")
                events.flush()
            try:
                evidence=knowledge_record['batches'][batch['group']]['tool_output'] if use_knowledge else None
                result = solve(batch, provider, executor, config, emit, web=web,prepared_knowledge=evidence)
            except Exception as error:
                # Do not serialize exception strings: third-party errors may echo private inputs.
                result = {"status": "infrastructure_error", "error_type": type(error).__name__}
            save(folder / "result.json", result)
        if result["status"] == "completed":
            all_answers.update(result["answers"])
        manifest["batches"].append({"group": batch["group"], "folder": folder.name,
                                     "status": result["status"]})
        save(output / "manifest.json", manifest)
    complete = all(x["status"] == "completed" for x in manifest["batches"])
    manifest["status"] = "completed" if complete else "incomplete"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    save(output / "manifest.json", manifest)
    save(output / "answers.json", {"schema_version": 1, "exam_id": batches[0]["exam_id"],
         "submission_id": output.name, "status": manifest["status"], "demo": demo, "answers": all_answers})
    return 0 if complete else 2


class DemoProvider:
    """Protocol simulation only: never claims actual model/code execution."""
    def complete(self, messages, tools, deadline):
        if len(messages) == 2:
            content = {"action": "execute", "language": "python", "code": "print(2 + 3)", "stdin": ""}
        else:
            question = json.loads(messages[1]["content"])
            content = {"action": "final", "answers": {t["id"]: "DEMO ONLY: simulated answer 5"
                                                         for t in question["tasks"]}}
        return {"message": {"role": "assistant", "content": json.dumps(content)},
                "finish_reason": "stop", "usage": {}, "model": "offline-scripted-demo"}


class DemoExecutor:
    image_id = "DEMO-NO-EXECUTION"
    def execute(self, call, timeout=None):
        return {"status": "simulated", "stdout": "5\n", "stderr": "", "exit_code": 0,
                "notice": "No code was executed"}


SMOKE = {
    "python": "print(2 + 3)",
    "cpp": '#include <iostream>\nint main(){std::cout << 2+3 << "\\n";}',
    "java": 'public class Main { public static void main(String[] a){ System.out.println(2+3); }}',
    "javascript": "console.log(2+3);",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Portable programming-tool benchmark harness")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run-direct", help="One direct answer per batch, raw text; no agent or tools")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("export-direct", help="Pair raw direct responses to scoring parts without answer extraction")
    p.add_argument("--raw", required=True)
    p.add_argument("--batch-map", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("plan-search", help="Generate question-only keyword queries before running search")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("preview-search", help="Export English-preferred full question queries offline; no model or web call")
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("prepare-knowledge", help="Plan knowledge needs, search and review verbatim source passages before solving")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    for name in ("run", "check"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--dataset", required=True)
        if name == "run":
            p.add_argument("--output", required=True)
            p.add_argument("--search-plans", help="Frozen plans from plan-search for these exact inputs")
            p.add_argument("--knowledge-pack", help="Frozen evidence from prepare-knowledge")
    p = sub.add_parser("models")
    p.add_argument("--config", required=True)
    for name, field in (("web-search", "query"), ("web-read", "url")):
        p = sub.add_parser(name, help="Call the search SDK directly without a model")
        p.add_argument("--config", required=True)
        p.add_argument("--" + field, required=True)
    p = sub.add_parser("demo")
    p.add_argument("--output", required=True)
    for name in ("execute", "smoke"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        if name == "execute":
            p.add_argument("--language", choices=list(LANGUAGES), required=True)
            p.add_argument("--file", required=True)
            p.add_argument("--stdin", default="")
    p = sub.add_parser("render-pdf", help="Render explicitly selected PDF pages to question images")
    p.add_argument("--pdf", required=True)
    p.add_argument("--pages", required=True, help="1-based comma separated pages, e.g. 2,3")
    p.add_argument("--output", required=True)
    p = sub.add_parser("prepare-images", help="Build paired question/rubric image batches")
    p.add_argument("--dataset", required=True)
    p.add_argument("--materials", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("bundle-pdf", help="Combine question PDF and rubric for upstream scoring")
    p.add_argument("--questions", required=True)
    p.add_argument("--rubric", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("export-pdf", help="Export frozen non-demo answers to a submission PDF")
    p.add_argument("--answers", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command=='prepare-knowledge':
            from .knowledge import retrieve_knowledge,validate_settings
            config=validate_config(load(args.config))
            if config.get('web',{}).get('search_policy')!='knowledge':raise ValueError('Select knowledge search policy')
            settings=validate_settings(config.get('knowledge',{}));batches=packets(args.dataset)
            folder=Path(args.output);folder.mkdir(parents=True,exist_ok=False)
            provider=ChatProvider(config.get('knowledge_provider',config['provider']));web_config=dict(config['web'],content_processing='raw',max_results=settings['max_sources_per_topic'],max_output_chars=60000)
            web=TavilyWeb(web_config);records={}
            for index,packet in enumerate(batches,1):
                records[packet['group']]=retrieve_knowledge(packet,provider,web,settings,folder/('batch_%03d'%index))
                save(folder/'knowledge_pack.json',{'schema_version':1,'input_sha256':digest(batches),'batches':records})
            print('Prepared knowledge for',len(records),'batches; no solver answers or grades generated')
            return 0
        if args.command == "preview-search":
            import html
            from .web import initial_search_query,_focused_context
            from .query_text import query_from_packet
            batches=packets(args.dataset);folder=Path(args.output);folder.mkdir(parents=True,exist_ok=False)
            records=[]
            for packet in batches:
                query=initial_search_query(packet)
                audit=({'language_selection':'explicit_search_query_override','requires_source_review':True}
                       if packet.get('search_query') is not None else query_from_packet(packet,_focused_context)[1])
                records.append({'group':packet['group'],'task_ids':[t['id'] for t in packet['tasks']],
                                'query':query,'chars':len(query),'audit':audit})
            save(folder/'queries.json',{'schema_version':1,'input_sha256':digest(batches),'api_calls':0,'queries':records})
            (folder/'queries.txt').write_text('\n\n'.join('Group '+x['group']+' ('+', '.join(x['task_ids'])+')\n'+x['query'] for x in records)+'\n',encoding='utf-8')
            page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>搜索查询词预览</title><style>body{font:16px system-ui;max-width:1050px;margin:35px auto;padding:15px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:16px}</style><h1>英文优先的完整题干查询</h1><p>离线预览，无模型、搜索或评分调用。题号仅用于下列记录索引，不拼入查询。自动语言选择需复核，原题代码与数学符号保持原有抽取形式。</p>'
            for x in records:page+='<h2>'+html.escape(', '.join(x['task_ids']))+'</h2><pre>'+html.escape(x['query'])+'</pre><p>'+html.escape(str(x['audit']))+'</p>'
            (folder/'queries.html').write_text(page+'</html>',encoding='utf-8')
            print('Exported',len(records),'queries; no API calls')
            return 0
        if args.command == "run-direct":
            from .direct import run_direct
            return run_direct(load(args.config), args.dataset, args.output)
        if args.command == "export-direct":
            from .direct import export_direct
            export_direct(args.raw, args.batch_map, args.output)
            return 0
        if args.command == "plan-search":
            import time
            from .search_opt import plan_query
            config = validate_config(load(args.config))
            batches = packets(args.dataset)
            folder = Path(args.output); folder.mkdir(parents=True, exist_ok=False)
            provider = ChatProvider(config["provider"])
            plans = {}
            for packet in batches:
                plans[packet["group"]] = plan_query(packet, provider, time.monotonic()+config["provider"].get("timeout_seconds",120))
                save(folder / "query_plans.json", {"input_sha256":digest(batches),"plans":plans})
            return 0
        if args.command == "prepare-images":
            from .materials import prepare
            prepare(args.dataset, args.materials, args.output)
            print("Prepared solver/questions.json and grading_batches.json; no API calls")
            return 0
        if args.command == "bundle-pdf":
            from .materials import bundle
            bundle(args.questions, args.rubric, args.output)
            return 0
        if args.command == "export-pdf":
            from .materials import export_answers
            export_answers(args.answers, args.output)
            return 0
        if args.command == "demo":
            import tempfile
            with tempfile.TemporaryDirectory() as temporary:
                data = Path(temporary) / "questions.json"
                save(data, {"exam_id": "synthetic-demo", "tasks": [{"id": "1.a", "question": "What is 2+3?"}]})
                config = {"provider": {"base_url": "https://api.swissai.svc.cscs.ch/v1", "model": "offline-demo"},
                          "agent": {"protocol": "json", "max_tool_calls": 1}, "executor": {}}
                code = run(config, data, args.output, DemoProvider(), DemoExecutor(), demo=True)
            print("Offline simulation finished. No API call or code execution occurred.")
            return code
        if args.command == "render-pdf":
            pages = sorted(set(int(x) for x in args.pages.split(",")))
            if not pages or min(pages) < 1:
                raise ValueError("Page numbers must be positive")
            binary = shutil.which("pdftoppm")
            if not binary:
                raise RuntimeError("Install Poppler (pdftoppm) to render PDFs")
            folder = Path(args.output)
            folder.mkdir(parents=True, exist_ok=False)
            source = Path(args.pdf).resolve()
            for page in pages:
                subprocess.run([binary, "-f", str(page), "-l", str(page), "-scale-to", "2000", "-singlefile",
                                "-png", str(source), str(folder / ("page_%03d" % page))], check=True, timeout=90,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            save(folder / "source.json", {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                                         "pages": pages, "scale_to": 2000})
            print("Rendered", len(pages), "pages")
            return 0
        config = validate_config(load(args.config))
        if args.command == "check":
            batches = packets(args.dataset)
            print(json.dumps({"status": "valid", "batches": len(batches),
                              "tasks": sum(len(b["tasks"]) for b in batches),
                              "docker_available": bool(shutil.which("docker")),
                              "note": "Offline schema/assets check; model capabilities not verified"}))
            return 0
        if args.command == "models":
            print(json.dumps(ChatProvider(config["provider"]).models(), ensure_ascii=False, indent=2))
            return 0
        if args.command in ("web-search", "web-read"):
            settings = config.get("web", {})
            if not web_enabled(settings):
                raise ValueError("Enable web tools in this configuration first")
            field = "query" if args.command == "web-search" else "url"
            result = TavilyWeb(settings).execute(args.command.replace("-", "_"), {field: getattr(args, field)})
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["status"] == "completed" else 2
        if args.command in ("execute", "smoke"):
            executor = DockerExecutor(config["executor"])
            if args.command == "execute":
                print(json.dumps(executor.execute({"language": args.language,
                      "code": Path(args.file).read_text(encoding="utf-8"), "stdin": args.stdin}), ensure_ascii=False, indent=2))
                return 0
            success = True
            for language, code in SMOKE.items():
                result = executor.execute({"language": language, "code": code})
                ok = result["status"] == "completed" and result["stdout"].strip() == "5"
                print(language, "PASS" if ok else "FAIL", json.dumps(result, ensure_ascii=False))
                success &= ok
            return 0 if success else 2
        return run(config, args.dataset, args.output, search_plans=args.search_plans,knowledge_pack=args.knowledge_pack)
    except (ValueError, RuntimeError, OSError, KeyError, ImportError, subprocess.SubprocessError) as error:
        # Fixed class diagnostics avoid accidental input/key disclosure from arbitrary exceptions.
        print("Failed:", type(error).__name__, "- check configuration, endpoint, paths and Docker; no scores were generated.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
