import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from code_harness.agent import solve
from code_harness.prompts import build_system_prompt
from code_harness.cli import run, validate_config
from code_harness.data import save, packets
from code_harness.web import TavilyWeb, validate_call, validate_url, TOOLS, initial_search_query
from test_harness import CONFIG, PACKET, Scripted, DemoExecutor


class WebTests(unittest.TestCase):
    def test_default_policy_searches_before_first_model_call(self):
        cfg=self.config();cfg['web'].pop('search_policy')
        web,client=self.adapter();order=[]
        response=client.search.return_value
        client.search.side_effect=lambda **kwargs:(order.append('search') or response)
        class Provider(Scripted):
            def complete(self,*args):
                order.append('model');return super().complete(*args)
        provider=Provider(['{"action":"final","answers":{"1.a":"5"}}']);events=[]
        result=solve(PACKET,provider,DemoExecutor(),cfg,events.append,web=web)
        self.assertEqual(order,['search','model'])
        self.assertEqual(result['tool_counts'],{'execute_code':0,'web_search':1,'web_read':0})
        self.assertEqual(events[0]['requested_by'],'harness')
        self.assertIn('pre_answer_web_search',provider.seen[0][-1]['content'])
        self.assertIn('Reference',provider.seen[0][-1]['content'])
        self.assertIn('mandatory',provider.seen[0][0]['content'])
        self.assertNotIn('Search action:',provider.seen[0][0]['content'])

    def test_presearch_then_autonomous_code_execution(self):
        cfg=self.config();cfg['web'].update(search_policy='always',max_calls=1)
        web,client=self.adapter();events=[]
        provider=Scripted(['{"action":"execute","language":"python","code":"print(5)"}',
                           '{"action":"final","answers":{"1.a":"5"}}'])
        result=solve(PACKET,provider,DemoExecutor(),cfg,events.append,web=web)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['tool_counts'],{'execute_code':1,'web_search':1,'web_read':0})
        self.assertEqual([e['tool_name'] for e in events if e['event']=='tool_result'],['web_search','execute_code'])
        client.search.assert_called_once()

    def test_presearch_is_not_repeated_on_protocol_repair(self):
        cfg=self.config();cfg['web']['search_policy']='always'
        web,client=self.adapter()
        provider=Scripted(['{"action":"web_search","query":"extra search"}',
                           '{"action":"final","answers":{"1.a":"5"}}'])
        result=solve(PACKET,provider,DemoExecutor(),cfg,lambda e:None,web=web)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['protocol_errors'],1)
        self.assertEqual(result['tool_counts']['web_search'],1)
        client.search.assert_called_once()

    def test_native_presearch_is_evidence_not_an_unpaired_tool_message(self):
        cfg=self.config(native=True);cfg['web']['search_policy']='always'
        web,client=self.adapter()
        class Provider(Scripted):
            def complete(self,messages,tools,deadline):
                self.tool_names=[t['function']['name'] for t in tools]
                return super().complete(messages,tools,deadline)
        provider=Provider(['{"action":"final","answers":{"1.a":"5"}}'])
        result=solve(PACKET,provider,DemoExecutor(),cfg,lambda e:None,web=web)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(provider.tool_names,['execute_code'])
        self.assertEqual([m['role'] for m in provider.seen[0]],['system','user','user'])

    def test_failed_presearch_stops_before_answer_and_redacts_error(self):
        cfg=self.config();cfg['web']['search_policy']='always'
        web,client=self.adapter();client.search.side_effect=RuntimeError('SECRET KEY')
        provider=Scripted([]);events=[]
        result=solve(PACKET,provider,DemoExecutor(),cfg,events.append,web=web)
        self.assertEqual(result['status'],'presearch_failed')
        self.assertEqual(result['tool_counts']['web_search'],1)
        self.assertEqual(provider.seen,[])
        self.assertNotIn('SECRET KEY',json.dumps(events))

    def test_empty_presearch_results_still_allow_answer(self):
        cfg=self.config();cfg['web']['search_policy']='always'
        web,client=self.adapter();client.search.return_value={'results':[]}
        provider=Scripted(['{"action":"final","answers":{"1.a":"5"}}'])
        result=solve(PACKET,provider,DemoExecutor(),cfg,lambda e:None,web=web)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['presearch']['result_count'],0)
        self.assertEqual(result['tool_counts']['web_search'],1)

    def test_presearch_requires_adapter_and_checks_input_before_network(self):
        cfg=self.config();cfg['web']['search_policy']='always'
        result=solve(PACKET,Scripted([]),DemoExecutor(),cfg,lambda e:None)
        self.assertEqual(result['status'],'presearch_unavailable')
        web,client=self.adapter();cfg['agent']['context_budget']=100
        result=solve(PACKET,Scripted([]),DemoExecutor(),cfg,lambda e:None,web=web)
        self.assertEqual(result['status'],'context_limit')
        client.search.assert_not_called()

    def test_query_uses_question_projection_or_explicit_override(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'q.json';save(p,{'exam_id':'Exam_A','tasks':[{'id':'q1','group':'1',
                'context':'Undirected graph with six vertices.',
                'question':'How many paths in this graph?','reference_text':'PRIVATE KEY','rubric':'PRIVATE RUBRIC'}]})
            packet=packets(p)[0];query=initial_search_query(packet)
            self.assertIn('How many paths',query);self.assertNotIn('PRIVATE',query)
            self.assertIn('six vertices',query)
            packet['search_query']='Exact public problem title';self.assertEqual(initial_search_query(packet),'Exact public problem title')
            save(p,{'tasks':[{'id':'q1','question':'Q','search_query':'a'},{'id':'q2','group':'q1','question':'Q','search_query':'b'}]})
            with self.assertRaises(ValueError):packets(p)

    def test_presearch_budget_and_policy_validation(self):
        cfg=self.config();cfg['web'].update(search_policy='always',max_calls=0)
        with self.assertRaises(ValueError):validate_config(cfg)
        cfg['web'].update(search_policy='unknown',max_calls=1)
        with self.assertRaises(ValueError):validate_config(cfg)

    def test_query_targets_the_requested_part_on_a_shared_pdf_page(self):
        packet=copy.deepcopy(PACKET);packet['tasks'][0].update(id='1.d',
            context='(1.c) Unrelated hash insertion. (1.d) Find the running time. (1.e) Unrelated sorting.',
            question='Select the answer for 1.d.')
        query=initial_search_query(packet)
        self.assertIn('Find the running time',query)
        self.assertNotIn('hash insertion',query)
        self.assertNotIn('Unrelated sorting',query)

    def test_search_returns_body_in_one_sdk_call(self):
        web,client=self.adapter()
        client.search.return_value={'results':[{'url':'https://docs.python.org/3/',
            'content':'Short search snippet','raw_content':'Extracted page body with full explanation.'}]}
        result=web.execute('web_search',{'query':'question text'})
        self.assertEqual(result['results'][0]['content'],'Extracted page body with full explanation.')
        self.assertEqual(result['results'][0]['content_source'],'page_text')
        self.assertTrue(client.search.call_args.kwargs['include_raw_content'])
        client.search.assert_called_once();client.extract.assert_not_called()

    def test_missing_search_body_is_explicitly_a_snippet(self):
        web,client=self.adapter()
        client.search.return_value={'results':[{'url':'https://docs.python.org/3/',
            'content':'Only a search snippet','raw_content':None}]}
        result=web.execute('web_search',{'query':'question text'})
        self.assertEqual(result['results'][0]['content'],'Only a search snippet')
        self.assertEqual(result['results'][0]['content_source'],'search_snippet')

    def test_enabled_web_does_not_force_search(self):
        web,client=self.adapter()
        provider=Scripted(['{"action":"final","answers":{"1.a":"5"}}'])
        result=solve(PACKET,provider,DemoExecutor(),self.config(),lambda e:None,web=web)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['tool_counts']['web_search'],0)
        client.search.assert_not_called();client.extract.assert_not_called()

    def test_question_search_policy_and_unrestricted_public_results(self):
        cfg=self.config();cfg['web']['include_domains']=[]
        prompt=build_system_prompt(PACKET,cfg)
        self.assertIn('original exam questions',prompt)
        self.assertIn('publicly available solutions',prompt)
        self.assertIn('Web scope: public HTTPS websites.',prompt)
        self.assertNotIn('Do not search for this examination',prompt)
        self.assertIn('publicly available solutions',TOOLS[0]['function']['description'])
        web,client=self.adapter(include_domains=[])
        client.search.return_value={'results':[{'url':'https://example.org/exams/problem.pdf','content':'Public question'}]}
        result=web.execute('web_search',{'query':'original exam question text'})
        self.assertEqual(result['results'][0]['url'],'https://example.org/exams/problem.pdf')
        self.assertNotIn('include_domains',client.search.call_args.kwargs)
        self.assertNotIn('include_domains_mode',client.search.call_args.kwargs)

    def test_tool_inventory_and_independent_budgets(self):
        cfg=self.config();cfg['agent']['max_tool_calls']=3;cfg['web']['max_calls']=7
        prompt=build_system_prompt(PACKET,cfg)
        for name in ['execute_code:', 'web_search:', 'web_read:']:self.assertIn(name,prompt)
        self.assertIn('at most 3 calls',prompt)
        self.assertIn('at most 7 calls in total',prompt)
        self.assertIn('docs.python.org',prompt)
        self.assertNotIn('when useful',prompt)
        self.assertNotIn('You may search',prompt)
        cfg['agent']['max_tool_calls']=0
        self.assertNotIn('execute_code:',build_system_prompt(PACKET,cfg))

    def test_native_prompt_uses_function_definitions(self):
        prompt=build_system_prompt(PACKET,self.config(native=True))
        self.assertIn('supplied function definitions',prompt)
        self.assertNotIn('Code action:',prompt)
        self.assertNotIn('Search action:',prompt)

    def config(self, native=False):
        config = copy.deepcopy(CONFIG)
        config["web"] = {"enabled": True, "search_policy": "auto", "max_calls": 2, "include_domains": ["docs.python.org"]}
        config["agent"]["protocol"] = "native" if native else "json"
        return config

    def adapter(self, **settings):
        client = Mock()
        client.search.return_value = {"results": [
            {"url": "https://docs.python.org/3/", "title": "Python", "content": "Reference"},
            {"url": "https://elsewhere.example/", "content": "Excluded"}]}
        client.extract.return_value = {"results": [
            {"url": "https://docs.python.org/3/", "raw_content": "Page content"}]}
        return TavilyWeb(dict(self.config()["web"], **settings), client=client), client

    def test_sdk_search_and_read_arguments_and_filter(self):
        web, client = self.adapter()
        result = web.execute("web_search", {"query": "Python docs"}, timeout=3)
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(client.search.call_args.kwargs["timeout"], 3)
        self.assertFalse(client.search.call_args.kwargs["include_answer"])
        self.assertEqual(client.search.call_args.kwargs["include_domains"], ["docs.python.org"])
        result = web.execute("web_read", {"url": "https://docs.python.org/3/"})
        self.assertEqual(result["results"][0]["content"], "Page content")
        self.assertEqual(client.extract.call_args.kwargs["urls"], ["https://docs.python.org/3/"])

    @unittest.skipUnless(importlib.util.find_spec("tavily"), "Install the web extra to test the actual SDK")
    def test_actual_sdk_serialization_without_network(self):
        import requests
        from tavily import TavilyClient
        captured = []
        class Transport(requests.adapters.BaseAdapter):
            def send(self, request, **kwargs):
                self.assert_request(request)
                captured.append((request.url, json.loads(request.body), kwargs["timeout"]))
                response = requests.Response(); response.status_code = 200
                response._content = json.dumps({"results": [{"url": "https://docs.python.org/3/",
                    "content": "Search", "raw_content": "Page"}]}).encode()
                return response
            def assert_request(self, request):
                if not request.url.startswith("https://api.tavily.com/"):
                    raise AssertionError("Unexpected SDK endpoint")
            def close(self): pass
        with requests.Session() as session:
            session.mount("https://", Transport())
            sdk = TavilyClient(api_key="offline-test-placeholder", session=session)
            web = TavilyWeb(self.config()["web"], client=sdk)
            self.assertEqual(web.execute("web_search", {"query": "docs"}, timeout=2)["status"], "completed")
            self.assertEqual(web.execute("web_read", {"url": "https://docs.python.org/3/"}, timeout=2)["status"], "completed")
        self.assertEqual([x[0] for x in captured], ["https://api.tavily.com/search", "https://api.tavily.com/extract"])
        self.assertEqual(captured[0][1]["include_domains"], ["docs.python.org"])
        self.assertTrue(captured[0][1]["include_raw_content"])
        self.assertEqual(captured[1][1]["urls"], ["https://docs.python.org/3/"])
        self.assertTrue(all(x[2] == 2 for x in captured))

    def test_json_search_read_final_without_docker(self):
        cfg = self.config(); cfg["agent"]["max_tool_calls"] = 0
        web, client = self.adapter()
        provider = Scripted(['{"action":"web_search","query":"Python docs"}',
            '{"action":"web_read","url":"https://docs.python.org/3/"}',
            '{"action":"final","answers":{"1.a":"5"}}'])
        events = []
        result = solve(PACKET, provider, None, cfg, events.append, web=web)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_counts"], {"execute_code": 0, "web_search": 1, "web_read": 1})
        self.assertNotIn("or external information", provider.seen[0][0]["content"])
        self.assertEqual([e["tool_name"] for e in events if e["event"] == "tool_result"], ["web_search", "web_read"])
        self.assertIn("Reference", provider.seen[1][-1]["content"])

    def test_native_mixed_tools_and_pairing(self):
        cfg = self.config(native=True); web, _ = self.adapter()
        calls = [{"id": identity, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                 for identity, name, args in [
                     ("c1", "web_search", {"query": "Python docs"}),
                     ("c2", "execute_code", {"language": "python", "code": "print(5)"})]]
        provider = Scripted([{"content": None, "tool_calls": calls},
                             '{"action":"final","answers":{"1.a":"5"}}'])
        result = solve(PACKET, provider, DemoExecutor(), cfg, lambda e: None, web=web)
        self.assertEqual(result["status"], "completed")
        self.assertEqual([m["tool_call_id"] for m in provider.seen[1] if m["role"] == "tool"], ["c1", "c2"])

    def test_native_budget_batch_is_atomic(self):
        cfg = self.config(native=True); cfg["web"]["max_calls"] = 1
        web, client = self.adapter()
        calls = [{"id": str(i), "function": {"name": "web_search", "arguments": '{"query":"docs"}'}} for i in range(2)]
        result = solve(PACKET, Scripted([{"tool_calls": calls}]), None, cfg, lambda e: None, web=web)
        self.assertEqual(result["status"], "tool_budget_exceeded")
        client.search.assert_not_called()

    def test_invalid_native_batch_does_not_execute_first_call(self):
        cfg = self.config(native=True); web, client = self.adapter()
        calls = [{"id": "ok", "function": {"name": "web_search", "arguments": '{"query":"docs"}'}},
                 {"id": "bad", "function": {"name": "web_read", "arguments": '{"url":"file:///secret"}'}}]
        result = solve(PACKET, Scripted([{"tool_calls": calls}]), None, cfg, lambda e: None, web=web)
        self.assertEqual(result["status"], "invalid_model_protocol")
        client.search.assert_not_called()

    def test_disabled_web_does_not_call_sdk(self):
        web, client = self.adapter()
        result = solve(PACKET, Scripted(['{"action":"web_search","query":"docs"}']), None, CONFIG,
                       lambda e: None, web=web)
        self.assertEqual(result["status"], "tool_budget_exceeded")
        client.search.assert_not_called()

    def test_output_bounded_including_escaped_text(self):
        web, client = self.adapter(max_output_chars=512)
        client.search.return_value = {"results": [{"url": "https://docs.python.org/3/",
            "title": "t" * 10000, "content": 'short snippet', "raw_content": '"\\\n' * 20000}] * 5}
        result = web.execute("web_search", {"query": "docs"})
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 512)

    def test_sdk_error_redaction_and_recovery(self):
        cfg = self.config(); web, client = self.adapter()
        client.search.side_effect = RuntimeError("SECRET TOKEN")
        provider = Scripted(['{"action":"web_search","query":"docs"}',
                             '{"action":"final","answers":{"1.a":"5"}}'])
        events = []
        result = solve(PACKET, provider, None, cfg, events.append, web=web)
        self.assertEqual(result["status"], "completed")
        self.assertNotIn("SECRET TOKEN", json.dumps(events))
        self.assertIn('"status": "error"', provider.seen[1][-1]["content"])

    def test_url_restrictions(self):
        for url in ["file:///secret", "http://example.com", "https://localhost", "https://127.0.0.1",
                    "https://user:pass@example.com", "https://a.internal", "https://docs.python.org.evil.com"]:
            with self.assertRaises(ValueError): validate_url(url, ["docs.python.org"])
        self.assertEqual(validate_url("https://docs.python.org/3/", ["python.org"]), "https://docs.python.org/3/")

    def test_unknown_arguments_rejected(self):
        for args in [{"query": ""}, {"query": "docs", "api_key": "x"}, {"url": "https://example.com"}]:
            with self.assertRaises(ValueError): validate_call("web_search", args, {})

    def test_bad_config_and_embedded_key_rejected(self):
        for settings in [{"api_key": "x"}, {"enabled": "true"}, {"max_calls": True},
                         {"provider": "unknown"}, {"include_domains": ["https://example.com"]},
                         {"timeout_seconds": float("nan")}, {"max_output_chars": 0}]:
            cfg = self.config(); cfg["web"] = settings
            with self.assertRaises(ValueError): validate_config(cfg)

    def test_missing_key_fails_without_request(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError): TavilyWeb({"enabled": True})

    def test_cli_run_records_web_results_and_counts(self):
        cfg = self.config(); cfg["agent"]["max_tool_calls"] = 0
        web, client = self.adapter()
        provider = Scripted(['{"action":"web_search","query":"docs"}',
                             '{"action":"final","answers":{"1.a":"5"}}'])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); save(root / "q.json", {"tasks": [{"id": "1.a", "question": "q"}]})
            with patch("code_harness.cli.DockerExecutor", side_effect=AssertionError("No Docker needed")):
                code = run(cfg, root / "q.json", root / "run", provider=provider, web=web)
            self.assertEqual(code, 0)
            self.assertIn('"tool_name": "web_search"', (root / "run/batch_001/events.jsonl").read_text())
            result = json.loads((root / "run/batch_001/result.json").read_text())
            self.assertEqual(result["tool_counts"]["web_search"], 1)


if __name__ == "__main__":
    unittest.main()
