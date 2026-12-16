"""Bounded agent loop; answers are frozen before any external grading."""
import json
import time
from .data import user_content, readable_content, strict_loads
from .executor import TOOL, validate_call
from .web import (TOOLS as WEB_TOOLS, enabled as web_enabled, validate_call as validate_web_call,
                  search_first, initial_search_query)
from .prompts import build_system_prompt


def context_cost(messages, image_tokens):
    """Conservative configurable heuristic, NOT a model tokenizer guarantee."""
    count = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                count += image_tokens if block.get("type") == "image_url" else len(block.get("text", ""))
        elif isinstance(content, str):
            count += len(content)
        count += len(json.dumps(message.get("tool_calls", []), ensure_ascii=False))
        count += len(message.get("reasoning_content") or "") + 32
    return count


def final_answers(value, ids):
    if not isinstance(value, dict) or set(value) != {"action", "answers"} or value.get("action") != "final":
        raise ValueError("Expected final action")
    answers = value.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(ids):
        raise ValueError("Final answers must match every task ID exactly")
    def allowed(value):
        return isinstance(value, (str, bool, int, float)) or (isinstance(value, list) and all(isinstance(x, (str, bool, int, float)) for x in value))
    if not all(allowed(v) for v in answers.values()):
        raise ValueError("Answers must be text, scalars or selection arrays")
    return {k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, allow_nan=False) for k, v in answers.items()}


def input_limit(messages, policy, model):
    estimated = context_cost(messages, policy.get("image_token_estimate", 4096))
    reserve = 64 if model.get("max_tokens") == "auto" else model.get("max_tokens", 4096)
    if estimated + reserve + 1024 > policy.get("context_budget", 32000):
        return {"status": "context_limit", "estimated_input_tokens": estimated}
    images = sum(1 for message in messages if isinstance(message.get("content"), list)
                 for block in message["content"] if block.get("type") == "image_url")
    if images > policy.get("max_images", 8):
        return {"status": "image_limit"}
    return None


def solve(packet, provider, executor, config, emit, web=None, prepared_knowledge=None):
    policy, model = config["agent"], config["provider"]
    native = policy.get("protocol", "json") == "native"
    max_calls = policy.get("max_tool_calls", 8)
    web_config = config.get("web", {})
    use_web = web_enabled(web_config)
    presearch = search_first(web_config)
    model_web = use_web and not presearch
    available = ([TOOL] if max_calls else []) + (WEB_TOOLS if model_web else [])
    tools = available if native and available else None
    system = build_system_prompt(packet, config)
    input_config = config.get("input", {})
    content = readable_content(packet, input_config.get("mode", "images")) if input_config.get("layout") == "readable" else user_content(packet,input_config.get('mode','images'))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    deadline = time.monotonic() + policy.get("batch_timeout_seconds", 300)
    calls, usage, turns, protocol_errors = 0, [], 0, 0
    counts = {"execute_code": 0, "web_search": 0, "web_read": 0}
    ids = [x["id"] for x in packet["tasks"]]
    presearch_record = None
    if presearch and web_config.get("search_policy")=="knowledge":
        if not isinstance(prepared_knowledge,dict) or prepared_knowledge.get('status')!='completed' or prepared_knowledge.get('kind')!='question_aligned_knowledge':
            return {'status':'prepared_knowledge_unavailable','tool_calls':0,'tool_counts':counts,'usage':[]}
        messages.append({'role':'user','content':json.dumps({'pre_answer_knowledge':prepared_knowledge},ensure_ascii=False)})
        emit({'event':'knowledge_evidence','phase':'pre_answer','evidence':prepared_knowledge})
        presearch_record={'mode':'prepared_knowledge','coverage':prepared_knowledge.get('coverage',[])}
    elif presearch:
        limit = input_limit(messages, policy, model)
        if limit:
            return dict(limit, tool_calls=calls, usage=usage, tool_counts=counts)
        if web is None:
            return {"status": "presearch_unavailable", "tool_calls": calls, "usage": usage, "tool_counts": counts}
        try:
            query = initial_search_query(packet)
        except ValueError:
            return {"status": "presearch_query_unavailable", "tool_calls": calls, "usage": usage, "tool_counts": counts}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"status": "timeout", "tool_calls": calls, "usage": usage, "tool_counts": counts}
        calls += 1; counts["web_search"] += 1
        started = time.monotonic()
        try:
            output = web.execute("web_search", {"query": query}, timeout=remaining)
        except Exception as error:
            output = {"status": "error", "error_type": type(error).__name__}
        emit({"event": "tool_result", "turn": -1, "call_id": None, "tool_name": "web_search",
              "requested_by": "harness", "phase": "pre_answer", "arguments": {"query": query},
              "result": output, "elapsed_seconds": round(time.monotonic() - started, 6)})
        presearch_record = {"query": query, "status": output.get("status"),
                            "result_count": len(output.get("results", []))}
        if output.get("status") != "completed":
            return {"status": "presearch_failed", "presearch": presearch_record,
                    "tool_calls": calls, "usage": usage, "tool_counts": counts}
        from .question_input import without_query_metadata
        messages.append({"role": "user", "content": json.dumps({
            "pre_answer_web_search": {"query_provenance": "retrieval_only_seed_omitted", "tool_output": without_query_metadata(output)}}, ensure_ascii=False)})
    for turn in range(policy.get("max_turns", 12)):
        if time.monotonic() >= deadline:
            return {"status": "timeout", "tool_calls": calls, "usage": usage, "tool_counts": counts}
        limit = input_limit(messages, policy, model)
        if limit:
            return dict(limit, tool_calls=calls, usage=usage, tool_counts=counts)
        response = provider.complete(messages, tools, deadline)
        turns += 1
        usage.append(response.get("usage", {}))
        emit({"event": "model_response", "turn": turn, "response": response})
        if time.monotonic() >= deadline:
            return {"status": "timeout", "tool_calls": calls, "usage": usage, "tool_counts": counts}
        if response.get("finish_reason") in ("length", "content_filter"):
            return {"status": "model_" + response["finish_reason"], "tool_calls": calls, "usage": usage,
                    "tool_counts": counts}
        raw = dict(response["message"])
        # A legacy provider adapter must not turn malformed tool actions into a final
        # submission. Validate its recorded original response, never its fallback wrapper.
        if isinstance(response.get("raw_content_before_transport_normalization"), str):
            raw["content"] = response["raw_content_before_transport_normalization"]
        elif response.get("raw_final_text_fallback"):
            raw["content"] = ""
        # Preserve reasoning_content where required by some reasoning backends.
        message = {k: raw[k] for k in ("content", "tool_calls", "reasoning_content") if k in raw}
        message["role"] = "assistant"
        messages.append(message)
        try:
            if native and raw.get("tool_calls"):
                requested = raw["tool_calls"]
                actions = []
                for item in requested:
                    name = item["function"]["name"]
                    if name not in ("execute_code", "web_search", "web_read"):
                        raise ValueError("Unknown tool name")
                    actions.append((item["id"], name, strict_loads(item["function"]["arguments"])))
            else:
                action = strict_loads(raw.get("content") or "")
                if action.get("action") == "final":
                    answers = final_answers(action, ids)
                    result = {"status": "completed", "answers": answers, "tool_calls": calls,
                            "model_final_answers": action["answers"],
                            "turns": turns, "usage": usage, "protocol_errors": protocol_errors,
                            "tool_counts": counts}
                    if presearch_record is not None:
                        result["presearch"] = presearch_record
                    return result
                name = {"execute": "execute_code", "web_search": "web_search", "web_read": "web_read"}.get(action.get("action"))
                if native or name is None:
                    raise ValueError("Expected execute or final action")
                actions = [(None, name, {k: v for k, v in action.items() if k != "action"})]
            requested_code = sum(name == "execute_code" for _, name, _ in actions)
            requested_web = len(actions) - requested_code
            if requested_web and presearch:
                raise ValueError("Model-requested web actions are disabled in this mode")
            if (counts["execute_code"] + requested_code > max_calls or
                    counts["web_search"] + counts["web_read"] + requested_web >
                    (web_config.get("max_calls", 4) if use_web else 0)):
                return {"status": "tool_budget_exceeded", "tool_calls": calls, "usage": usage,
                        "tool_counts": counts}
            # Validate the whole native batch before causing any side effects.
            for _, name, arguments in actions:
                if name == "execute_code":
                    validate_call(arguments)
                    if executor is None:
                        raise ValueError("Code executor is disabled")
                else:
                    validate_web_call(name, arguments, web_config)
                    if web is None:
                        raise ValueError("Web adapter is disabled")
            for call_id, name, arguments in actions:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {"status": "timeout", "tool_calls": calls, "usage": usage, "tool_counts": counts}
                calls += 1
                counts[name] += 1
                tool_start = time.monotonic()
                output = (executor.execute(arguments, timeout=remaining) if name == "execute_code" else
                          web.execute(name, arguments, timeout=remaining))
                emit({"event": "tool_result", "turn": turn, "call_id": call_id,
                      "tool_name": name, "arguments": arguments, "result": output,
                      "elapsed_seconds": round(time.monotonic() - tool_start, 6)})
                text = json.dumps({"tool_output": output}, ensure_ascii=False)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": text} if native
                                else {"role": "user", "content": text})
        except (ValueError, KeyError, TypeError, AttributeError):
            # Native partial tool histories cannot be safely continued after malformed calls.
            protocol_errors += 1
            enabled_actions = (["execute"] if max_calls else []) + (["web_search", "web_read"] if model_web else [])
            emit({"event": "protocol_error", "turn": turn, "count": protocol_errors, "enabled_actions": enabled_actions})
            if native or protocol_errors > policy.get("max_protocol_errors", 2):
                return {"status": "invalid_model_protocol", "tool_calls": calls, "usage": usage,
                        "protocol_errors": protocol_errors, "tool_counts": counts}
            messages.append({"role": "user", "content":
                "Your previous response did not satisfy the JSON action protocol. Return exactly one valid JSON "
                "object: final with answers for every requested ID, or ONE of these enabled actions: " + json.dumps(enabled_actions) + ". "
                "image_viewer, ocr and visual reasoning are NOT available. Attached images are already supplied; read them directly. "
                "If unreadable, say so in the relevant answer. Scalars and selection arrays are accepted answer values. "
                "Do not concatenate tool requests and final answers. After a tool request, wait for its result. "
                "Required answer IDs: " + json.dumps(ids, ensure_ascii=False) + ". "
                "Escape code newlines and quotes correctly inside JSON strings; use no Markdown fences. "
                "No tool was executed for this invalid action. Correct the format yourself and continue."})
    return {"status": "turn_limit", "tool_calls": calls, "usage": usage, "tool_counts": counts}
