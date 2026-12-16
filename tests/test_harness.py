import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from code_harness.agent import solve, final_answers
from code_harness.cli import DemoExecutor, DemoProvider, run, validate_config
from code_harness.data import packets, save, user_content
from code_harness.executor import DockerExecutor, validate_call, bounded_process
from code_harness.provider import ChatProvider
from code_harness.prompts import build_system_prompt

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "examples/config.json").read_text())
PACKET = {"group": "1", "exam_id": "test", "shared_context": "", "tasks": [
    {"id": "1.a", "question": "What is 2+3?", "context": "", "images": []}]}


class Scripted:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.seen = []
    def complete(self, messages, tools, deadline):
        self.seen.append(copy.deepcopy(messages))
        value = next(self.responses)
        if isinstance(value, str):
            value = {"content": value}
        return {"message": value, "finish_reason": "stop", "usage": {}}


class CoreTests(unittest.TestCase):
    def test_private_fields_removed(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "exam.json"
            save(path, {"parts": [{"part_id": "1.a", "problem_id": "1", "question_text": "test",
                 "reference_text": "SECRET", "rubric": "SECRET", "reference_image": "missing-secret.png"}]})
            result = packets(path)
            self.assertNotIn("SECRET", json.dumps(result))
            self.assertNotIn("SECRET", json.dumps(user_content(result[0])))

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "d.json"
            save(p, {"tasks": [{"id": "a", "question": "q"}] * 2})
            with self.assertRaises(ValueError): packets(p)

    def test_image_escape_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "data.json"
            save(p, {"tasks": [{"id": "a", "question": "q", "question_images": ["../secret.png"]}]})
            with self.assertRaises(ValueError): packets(p)

    def test_question_grouping(self):
        result = packets(ROOT / "examples/questions.json")
        self.assertEqual([len(x["tasks"]) for x in result], [2, 1])

    def test_json_tool_loop(self):
        events = []
        result = solve(PACKET, DemoProvider(), DemoExecutor(), CONFIG, events.append)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(events[1]["event"], "tool_result")

    def test_native_tool_result_pairing(self):
        cfg = copy.deepcopy(CONFIG); cfg["agent"]["protocol"] = "native"
        provider = Scripted([{"content": None, "reasoning_content": "checking", "tool_calls": [{
            "id": "call_1", "type": "function", "function": {"name": "execute_code", "arguments": json.dumps({
                "language": "python", "code": "print(5)"})}}]},
            json.dumps({"action": "final", "answers": {"1.a": "5"}})])
        result = solve(PACKET, provider, DemoExecutor(), cfg, lambda e: None)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(provider.seen[1][-1]["tool_call_id"], "call_1")
        self.assertEqual(provider.seen[1][-2]["reasoning_content"], "checking")

    def test_budget_stops_tool(self):
        cfg = copy.deepcopy(CONFIG); cfg["agent"]["max_tool_calls"] = 0
        result = solve(PACKET, DemoProvider(), None, cfg, lambda e: None)
        self.assertEqual(result["status"], "tool_budget_exceeded")

    def test_no_tools_baseline(self):
        cfg = copy.deepcopy(CONFIG); cfg["agent"]["max_tool_calls"] = 0
        result = solve(PACKET, Scripted([json.dumps({"action": "final", "answers": {"1.a": "5"}})]), None, cfg, lambda e: None)
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(result["status"], "completed")

    def test_missing_answers_fail(self):
        result = solve(PACKET, Scripted(['{"action":"final","answers":{}}'] * 3), None, CONFIG, lambda e: None)
        self.assertEqual(result["status"], "invalid_model_protocol")

    def test_markdown_not_silently_repaired(self):
        result = solve(PACKET, Scripted(['```json\n{}\n```'] * 3), None, CONFIG, lambda e: None)
        self.assertEqual(result["status"], "invalid_model_protocol")

    def test_model_can_correct_protocol_without_manual_answer_repair(self):
        provider = Scripted(['not JSON', '{"action":"final","answers":{"1.a":"5"}}'])
        events = []
        result = solve(PACKET, provider, None, CONFIG, events.append)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["protocol_errors"], 1)
        self.assertIn("Correct the format yourself", provider.seen[1][-1]["content"])
        self.assertTrue(any(e["event"] == "protocol_error" for e in events))

    def test_combined_tool_and_final_requires_repair_before_execution(self):
        call = '{"action":"execute","language":"python","code":"print(5)"}'
        final = '{"action":"final","answers":{"1.a":"5"}}'
        events = []
        provider = Scripted([call + final, call, final])
        result = solve(PACKET, provider, DemoExecutor(), CONFIG, events.append)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["protocol_errors"], 1)
        self.assertEqual([e['event'] for e in events],
                         ['model_response', 'protocol_error', 'model_response', 'tool_result', 'model_response'])
        self.assertIn("Do not concatenate", provider.seen[1][-1]['content'])

    def test_legacy_fallback_cannot_hide_combined_tool_request(self):
        call = '{"action":"execute","language":"python","code":"print(5)"}'
        final = '{"action":"final","answers":{"1.a":"5"}}'
        class LegacyAdapter(Scripted):
            def complete(self, *args):
                response = super().complete(*args)
                if len(self.seen) == 1:
                    response['raw_final_text_fallback'] = True
                    response['raw_content_before_transport_normalization'] = call + final
                return response
        provider = LegacyAdapter([final, call, final]);events = []
        result = solve(PACKET, provider, DemoExecutor(), CONFIG, events.append)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['tool_calls'], 1)
        self.assertEqual(result['protocol_errors'], 1)
        self.assertEqual(provider.seen[1][-2]['content'], call + final)

    def test_repeated_combined_actions_remain_failed_without_answers(self):
        mixed = '{"action":"execute","language":"python","code":"print(5)"}{"action":"final","answers":{"1.a":"5"}}'
        result = solve(PACKET, Scripted([mixed] * 3), DemoExecutor(), CONFIG, lambda e: None)
        self.assertEqual(result['status'], 'invalid_model_protocol')
        self.assertEqual(result['tool_calls'], 0)
        self.assertNotIn('answers', result)

    def test_final_with_tool_fields_is_rejected(self):
        bad = '{"action":"final","answers":{"1.a":"5"},"language":"python","code":"print(5)"}'
        result = solve(PACKET, Scripted([bad] * 3), DemoExecutor(), CONFIG, lambda e: None)
        self.assertEqual(result['status'], 'invalid_model_protocol')
        self.assertEqual(result['tool_calls'], 0)

    def test_tool_text_inside_an_answer_is_not_a_tool_request(self):
        answer = '{"action":"execute","language":"python","code":"print(5)"}'
        result = solve(PACKET, Scripted([json.dumps({'action':'final','answers':{'1.a':answer}})]),
                       DemoExecutor(), CONFIG, lambda e: None)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['tool_calls'], 0)
        self.assertEqual(result['answers']['1.a'], answer)

    def test_prompt_lists_only_available_tools_and_real_ids(self):
        baseline = copy.deepcopy(CONFIG);baseline['agent']['max_tool_calls'] = 0
        prompt = build_system_prompt(PACKET, baseline)
        self.assertIn('None. Return the final answers directly.', prompt)
        self.assertNotIn('execute_code:', prompt)
        self.assertNotIn('web_search:', prompt)
        code_prompt = build_system_prompt(PACKET, CONFIG)
        self.assertIn('execute_code:', code_prompt)
        self.assertNotIn('web_search:', code_prompt)
        self.assertIn('"1.a":"<answer text>"', code_prompt)
        self.assertNotIn('"task_id"', code_prompt)

    def test_saved_prompt_matches_the_prompt_sent_to_model(self):
        with tempfile.TemporaryDirectory() as t:
            dataset=Path(t)/'questions.json';out=Path(t)/'run'
            save(dataset, {'exam_id':'demo', 'tasks':[{'id':'q1','question':'2+3?'}]})
            provider=Scripted(['{"action":"final","answers":{"q1":"5"}}'])
            self.assertEqual(run(CONFIG, dataset, out, provider, DemoExecutor(), demo=True), 0)
            self.assertEqual((out/'batch_001/system_prompt.txt').read_text(encoding='utf-8'),
                             provider.seen[0][0]['content'])

    def test_context_limit(self):
        cfg = copy.deepcopy(CONFIG); cfg["agent"]["context_budget"] = 100
        result = solve(PACKET, None, None, cfg, lambda e: None)
        self.assertEqual(result["status"], "context_limit")

    def test_infrastructure_failure_retained(self):
        class Broken:
            def complete(self, *a): raise RuntimeError("PRIVATE-KEY-EXAMPLE")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "d.json"; save(p, {"tasks": [{"id": "a", "question": "q"}]})
            out = Path(t) / "run"
            code = run(CONFIG, p, out, Broken(), DemoExecutor(), demo=True)
            self.assertEqual(code, 2)
            self.assertNotIn("PRIVATE-KEY-EXAMPLE", (out / "batch_001/result.json").read_text())
            self.assertEqual(json.loads((out / "answers.json").read_text())["answers"], {})

    def test_demo_run_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "run"
            self.assertEqual(run(CONFIG, ROOT / "examples/questions.json", out, DemoProvider(), DemoExecutor(), True), 0)
            self.assertTrue(json.loads((out / "answers.json").read_text())["demo"])
            with self.assertRaises(FileExistsError):
                run(CONFIG, ROOT / "examples/questions.json", out, DemoProvider(), DemoExecutor(), True)

    def test_config_embedded_key_rejected(self):
        config = copy.deepcopy(CONFIG); config["provider"]["api_key"] = "secret"
        with self.assertRaises(ValueError): validate_config(config)

    def test_bad_budgets_rejected(self):
        for value in (-1, True, "8"):
            config = copy.deepcopy(CONFIG); config["agent"]["max_tool_calls"] = value
            with self.assertRaises(ValueError): validate_config(config)

    def test_tool_arguments_restricted(self):
        for call in [{"language": "shell", "code": "pwd"}, {"language": "python", "code": "x", "command": "evil"},
                     {"language": "python", "code": ""}]:
            with self.assertRaises(ValueError): validate_call(call)

    def test_docker_command_has_isolation(self):
        obj = DockerExecutor.__new__(DockerExecutor)
        obj.docker, obj.image_id = "docker", "sha256:fake"
        cmd = obj.command(Path("/tmp/example"), "test-container", "cpp")
        for flag in ["--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534"]:
            self.assertIn(flag, cmd)
        self.assertIn("type=bind,src=" + str(Path("/tmp/example")) + ",dst=/input,readonly", cmd)
        self.assertNotIn("--privileged", cmd)

    def test_docker_missing_is_fatal(self):
        with patch("code_harness.executor.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError): DockerExecutor({})

    def test_process_output_cap(self):
        result = bounded_process([sys.executable, "-c", "print('x'*100000)"], 5, 1000)
        self.assertEqual(result["status"], "output_limit")
        self.assertLessEqual(len(result["stdout"].encode()) + len(result["stderr"].encode()), 1000)

    def test_process_timeout(self):
        result = bounded_process([sys.executable, "-c", "import time; time.sleep(10)"], 0.15, 1000)
        self.assertEqual(result["status"], "timeout")

    def test_transport_requires_https(self):
        with patch.dict(os.environ, {"SWISSAI_API_KEY": "dummy"}):
            for base in ["http://example.com", "https://user:pass@example.com", "https://example.com/?key=secret"]:
                with self.assertRaises(ValueError): ChatProvider({"base_url": base})

    def test_auto_budget_is_local_and_sends_one_generation(self):
        from unittest.mock import Mock
        obj = ChatProvider.__new__(ChatProvider)
        obj.config = {"context_window": 262144}
        obj._request = Mock(return_value={"choices": [], "usage": {}})
        result = obj.completion_request({"max_tokens": "auto", "messages": []}, 999)
        self.assertEqual(obj._request.call_count,1)
        self.assertEqual(obj._request.call_args.args[1]["max_tokens"],32768)
        self.assertEqual(result["_harness_output_budget"]["online_probe_requests"],0)

    def test_auto_budget_does_not_require_server_token_usage(self):
        from unittest.mock import Mock
        obj = ChatProvider.__new__(ChatProvider); obj.config = {"context_window": 262144}
        obj._request = Mock(return_value={"usage": {}})
        result=obj.completion_request({"max_tokens": "auto"}, 999)
        self.assertFalse(result['_harness_output_budget']['exact'])
        self.assertEqual(obj._request.call_count, 1)

    def test_auto_config_requires_context_window(self):
        cfg = copy.deepcopy(CONFIG); cfg["provider"]["max_tokens"] = "auto"
        with self.assertRaises(ValueError): validate_config(cfg)
        cfg["provider"]["context_window"] = 262144
        self.assertEqual(validate_config(cfg)["provider"]["max_tokens"], "auto")

    def test_server_json_mode_only_on_format_repair(self):
        from unittest.mock import Mock
        obj = ChatProvider.__new__(ChatProvider)
        obj.config = {"model": "test", "json_mode_on_repair": True}
        obj.completion_request = Mock(return_value={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})
        obj.complete([{"role": "user", "content": "Question"}], None, 999)
        self.assertNotIn("response_format", obj.completion_request.call_args.args[0])
        obj.complete([{"role": "user", "content": "Your previous response did not satisfy the JSON action protocol. Correct it."}], None, 999)
        self.assertEqual(obj.completion_request.call_args.args[0]["response_format"], {"type": "json_object"})
