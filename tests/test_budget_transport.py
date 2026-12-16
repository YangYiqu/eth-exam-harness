import io,json,os,tempfile,threading,time,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from code_harness.budget import output_budget,estimate_input_tokens,node_kind
from code_harness.provider import ChatProvider
from code_harness.stream_transport import sse_lines,json_response
from code_harness.graph_feedback import StructuredModel,object_schema,string

class DelayedResponse:
    def __init__(self,events):self.events=events;self.closed=threading.Event()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def close(self):self.closed.set()
    def __iter__(self):
        for delay,line in self.events:
            if self.closed.wait(delay):return
            yield line

class Opener:
    def __init__(self,events,headers=0):self.events=events;self.headers=headers;self.timeouts=[]
    def open(self,req,timeout=None):
        self.timeouts.append(timeout)
        if self.headers:time.sleep(self.headers)
        return DelayedResponse(self.events)

class BudgetTests(unittest.TestCase):
    def test_multiplier_scales_explicit_call_ceiling_and_actual_payload(self):
        p=ChatProvider.__new__(ChatProvider)
        p.config={'context_window':1048576,'output_token_multiplier':4,'node_output_tokens':{'planning':8192}}
        p._request=Mock(return_value={})
        result=p.completion_request({'messages':[],'max_tokens':4096,'_harness_node_kind':'planning'},999)
        self.assertEqual(p._request.call_args.args[1]['max_tokens'],16384)
        self.assertEqual(result['_harness_output_budget']['base_node_output_limit'],4096)
        self.assertEqual(result['_harness_output_budget']['output_token_multiplier'],4)

    def test_multiplier_context_clipping_and_invalid_values(self):
        request={'messages':[],'max_tokens':'auto'}
        cap,meta=output_budget(request,{'context_window':131072,'output_token_multiplier':4})
        self.assertEqual(meta['node_output_limit'],131072)
        self.assertEqual(cap,meta['remaining_estimated_output_tokens'])
        for value in [0,-1,True,1.5,'4']:
            with self.subTest(value=value),self.assertRaises(ValueError):
                output_budget(request,{'context_window':131072,'output_token_multiplier':value})

    def test_auto_makes_exactly_one_generation_no_probe(self):
        p=ChatProvider.__new__(ChatProvider);p.config={'context_window':262144}
        p._request=Mock(return_value={'choices':[]})
        v=p.completion_request({'max_tokens':'auto','messages':[]},999)
        self.assertEqual(p._request.call_count,1)
        self.assertEqual(p._request.call_args.args[1]['max_tokens'],32768)
        self.assertEqual(v['_harness_output_budget']['online_probe_requests'],0)
    def test_image_base64_not_counted_as_text_but_reserve_included(self):
        def req(data):return {'messages':[{'role':'user','content':[{'type':'text','text':'中文 question'},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+data}}]}]}
        a=estimate_input_tokens(req('abc'),{});b=estimate_input_tokens(req('x'*1000000),{})
        self.assertEqual(a,b);self.assertEqual(a['image_count'],1)
        self.assertGreaterEqual(a['estimated_prompt_tokens'],16384+256)
    def test_json_schema_and_tools_consume_input_budget(self):
        a=estimate_input_tokens({'messages':[]},{})
        b=estimate_input_tokens({'messages':[],'tools':[{'description':'x'*2000}],'response_format':{'schema':'y'*1000}},{})
        self.assertGreater(b['estimated_prompt_tokens']-a['estimated_prompt_tokens'],3000)
    def test_node_limits_exact_label_override_and_fixed_global_ceiling(self):
        cfg={'context_window':262144,'node_output_tokens':{'planning':1000,'gap_decide_07':700}}
        req={'messages':[],'max_tokens':'auto','_harness_node_kind':'planning','_harness_node_label':'gap_decide_07'}
        self.assertEqual(output_budget(req,cfg)[0],700)
        self.assertEqual(output_budget(dict(req,max_tokens=500),cfg)[0],500)
        self.assertEqual(node_kind('evidence_filter_01'),'filter')
        self.assertEqual(node_kind('stopping_review_01'),'audit')
        self.assertEqual(node_kind('answer_revision',True),'final')
    def test_context_clips_limit_and_exhaustion_rejects_without_request(self):
        req={'messages':[{'role':'user','content':'x'*300}],'max_tokens':'auto'}
        cap,meta=output_budget(req,{'context_window':1024})
        self.assertEqual(cap+meta['estimated_prompt_tokens']+meta['safety_tokens'],1024)
        p=ChatProvider.__new__(ChatProvider);p.config={'context_window':1024};p._request=Mock()
        with self.assertRaises(ValueError):p.completion_request(dict(req,messages=[{'content':'x'*2000}]),999)
        p._request.assert_not_called()
    def test_transport_hints_never_reach_server(self):
        p=ChatProvider.__new__(ChatProvider);p.config={'context_window':262144};p._request=Mock(return_value={})
        p.completion_request({'messages':[],'max_tokens':'auto','_harness_node_kind':'audit','_harness_node_label':'check'},999)
        payload=p._request.call_args.args[1]
        self.assertEqual(payload['max_tokens'],2048);self.assertFalse(any(k.startswith('_harness_') for k in payload))
    def test_invalid_reserves_and_limits_fail_locally(self):
        for cfg in [{'node_output_tokens':{'answer':0}},{'context_window':262144,'image_token_reserve':-1}]:
            with self.assertRaises(ValueError):output_budget({'max_tokens':'auto','messages':[]},cfg)

    def test_cli_accepts_new_settings_and_rejects_invalid_limits(self):
        from code_harness.cli import validate_config
        cfg={'provider':{'base_url':'https://example.org/v1','model':'fixture','max_tokens':'auto','context_window':262144,
             'first_data_timeout_seconds':600,'stream_idle_timeout_seconds':120,'node_timeout_seconds':900,
             'node_output_tokens':{'planning':2048},'image_token_reserve':16384},'agent':{},'executor':{}}
        self.assertEqual(validate_config(cfg)['provider']['first_data_timeout_seconds'],600)
        for bad in [0,False,float('inf'),float('nan')]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                validate_config(dict(cfg,provider=dict(cfg['provider'],first_data_timeout_seconds=bad)))

class TimingTests(unittest.TestCase):
    def test_plain_answer_uses_transport_safety_size_not_quality_or_json_guard(self):
        class Immediate:
            def open(self,req,timeout=None):
                text='x'*81000
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':text},'finish_reason':'stop'}]})+'\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_BUDGET_KEY':'fixture'}):
            m=StructuredModel({'base_url':'https://example.org/v1','model':'fixture','api_key_env':'TEST_BUDGET_KEY',
                'max_tokens':100000,'max_public_answer_chars':1000000},d)
            m.provider.opener=Immediate()
            result=m.call('initial_answer','Answer',{},object_schema({'answer':string(1000000)}),text_output=True)
            self.assertEqual(len(result['answer']),81000)
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_BUDGET_KEY':'fixture'}):
            m=StructuredModel({'base_url':'https://example.org/v1','model':'fixture','api_key_env':'TEST_BUDGET_KEY',
                'max_tokens':100000,'max_public_answer_chars':80000,'public_stream_safety_chars':80000},d)
            m.provider.opener=Immediate()
            with self.assertRaisesRegex(ValueError,'transport safety size'):
                m.call('initial_answer','Answer',{},object_schema({'answer':string(1000000)}),text_output=True)

    def test_real_http_headers_and_socket_stall_obey_first_data_deadline(self):
        from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
        from urllib.request import Request,build_opener
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers();self.wfile.flush()
                time.sleep(.4)
                try:self.wfile.write(b'data: late\n\n');self.wfile.flush()
                except OSError:pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
        thread=threading.Thread(target=lambda:server.serve_forever(poll_interval=.01),daemon=True);thread.start()
        try:
            timing={};start=time.monotonic()
            with self.assertRaisesRegex(TimeoutError,'first_data_timeout'):
                list(sse_lines(build_opener(),Request('http://127.0.0.1:'+str(server.server_port)),start+1,
                    {'first_data_timeout_seconds':.12,'stream_idle_timeout_seconds':.5},timing))
            self.assertLess(time.monotonic()-start,.35);self.assertIn('headers_seconds',timing)
        finally:server.shutdown();server.server_close()

    def collect(self,opener,first=.3,idle=.06,total=1):
        timing={};lines=sse_lines(opener,None,time.monotonic()+total,{'first_data_timeout_seconds':first,'stream_idle_timeout_seconds':idle},timing)
        try:return list(lines),timing
        finally:lines.close()
    def test_first_data_may_take_longer_than_idle_limit(self):
        lines,t=self.collect(Opener([(.12,b'data: first\n'),(.01,b'data: second\n')]))
        self.assertEqual(len(lines),2);self.assertGreater(t['first_data_seconds'],.1)
    def test_empty_comments_do_not_extend_first_data_deadline(self):
        t={};o=Opener([(.02,b': keepalive\n')]*30)
        with self.assertRaisesRegex(TimeoutError,'first_data_timeout'):
            list(sse_lines(o,None,time.monotonic()+1,{'first_data_timeout_seconds':.12,'stream_idle_timeout_seconds':.5},t))
        self.assertEqual(t['timeout_stage'],'first_data_timeout');self.assertIsNone(t['first_data_seconds'])
    def test_idle_timeout_after_first_data(self):
        t={};o=Opener([(0,b'data: first\n'),(.3,b'data: late\n')])
        with self.assertRaisesRegex(TimeoutError,'stream_idle_timeout'):
            list(sse_lines(o,None,time.monotonic()+1,{'first_data_timeout_seconds':.5,'stream_idle_timeout_seconds':.06},t))
        self.assertEqual(t['data_events'],1)
    def test_total_deadline_wins_even_with_continuous_events(self):
        t={};o=Opener([(.02,b'data: active\n')]*100)
        with self.assertRaisesRegex(TimeoutError,'node_deadline'):
            list(sse_lines(o,None,time.monotonic()+.12,{'first_data_timeout_seconds':.5,'stream_idle_timeout_seconds':.5},t))
        self.assertGreater(t['data_events'],0)
    def test_header_open_block_cannot_extend_caller_deadline(self):
        t={};o=Opener([],headers=.3);start=time.monotonic()
        with self.assertRaisesRegex(TimeoutError,'node_deadline'):
            list(sse_lines(o,None,start+.06,{'first_data_timeout_seconds':.5},t))
        self.assertLess(time.monotonic()-start,.25)
    def test_json_nonstream_has_same_absolute_deadline(self):
        class Slow:
            def open(self,*args,**kw):time.sleep(.3);return io.BytesIO(b'{}')
        with self.assertRaisesRegex(TimeoutError,'node_deadline'):
            json_response(Slow(),None,time.monotonic()+.06,{'first_data_timeout_seconds':.5})
    def test_structured_logs_local_budget_and_first_content_no_probe(self):
        class Immediate:
            def __init__(self):self.payloads=[]
            def open(self,req,timeout=None):
                self.payloads.append(json.loads(req.data))
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':'{"value":"ok"}'}}]})+'\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_BUDGET_KEY':'fixture'}):
            m=StructuredModel({'base_url':'https://example.org/v1','model':'fixture','api_key_env':'TEST_BUDGET_KEY','max_tokens':'auto','context_window':262144},d)
            opener=Immediate();m.provider.opener=opener
            self.assertEqual(m.call('gap_decide','JSON',{},object_schema({'value':string(20)})),{'value':'ok'})
            folder=Path(d)/'model_calls/gap_decide_attempt_1'
            self.assertEqual(len(opener.payloads),1);self.assertFalse((folder/'budget_probe.json').exists())
            self.assertEqual(json.loads((folder/'output_budget.json').read_text())['max_tokens'],2048)
            timing=json.loads((folder/'timing.json').read_text());self.assertIsNotNone(timing['first_content_seconds'])
    def test_timeout_is_logged_not_treated_as_success(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_BUDGET_KEY':'fixture'}):
            m=StructuredModel({'base_url':'https://example.org/v1','model':'fixture','api_key_env':'TEST_BUDGET_KEY','max_tokens':100,'first_data_timeout_seconds':.06},d)
            m.provider.opener=Opener([(.3,b'data: late\n')])
            with self.assertRaisesRegex(TimeoutError,'first_data_timeout'):m.call('test','JSON',{},object_schema({'value':string(20)}))
            t=json.loads((Path(d)/'model_calls/test_attempt_1/timing.json').read_text())
            self.assertEqual(t['timeout_stage'],'first_data_timeout')

if __name__=='__main__':unittest.main()
