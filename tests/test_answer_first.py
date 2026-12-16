import io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from code_harness.graph_feedback import StructuredModel,object_schema,string
from code_harness.graph_answer_first import AnswerFirstWorkflow as FeedbackWorkflow
from code_harness.graph_integrity import exit_code_for_outcome

QUESTION={'id':'generic','text':'Compute the sum of 2 and 4.','initial_query':'addition of integers','image_data':[]}

class Web:
    def __init__(self,error=None):self.calls=0;self.error=error
    def execute(self,name,args):
        self.calls+=1
        if self.error:raise self.error
        self.last_raw_response={'results':[{'url':'https://example.org/math','title':'Addition',
            'raw_content':'Adding two integers combines their quantities. A calculation may be checked by a direct evaluation of the stated operands.'}]}
        return {'status':'completed'}

class Code:
    def __init__(self,error=None):self.calls=0;self.error=error
    def execute(self,args):
        self.calls+=1
        if self.error:raise self.error
        return {'status':'completed','exit_code':0,'stdout':'{"sum":6}','stderr':'','truncated':False}

class Model:
    config={'code_response_mode':'fenced_source'}
    def __init__(self):self.answers=[];self.calls=[];self.initial_failures=0;self.fail_revision=False;self.fail_plan=False;self.code_only=False;self.invalid_code=False
    def answer(self,label,prompt,data,images=()):
        self.answers.append((label,data))
        if label.startswith('initial') and self.initial_failures:
            self.initial_failures-=1;raise RuntimeError('Endpoint unavailable')
        if label=='answer_revision' and self.fail_revision:raise TimeoutError('Endpoint timeout')
        return '6, the sum of the supplied integers.' if label=='answer_revision' else '6'
    def call(self,label,prompt,data,schema,validator=None,images=(),**kwargs):
        self.calls.append((label,data))
        if label.startswith('decide'):
            if self.fail_plan:raise ValueError('Planner output invalid')
            action='execute_code' if self.code_only and not data['tool_evidence'] else 'finish'
            value={'action':action,'query':'Calculate the sum of the two original operands' if action=='execute_code' else '', 'url_id':''}
        elif label.startswith('code_source'):
            value={'language':'python','code':'import itertools' if self.invalid_code else 'import json\nprint(json.dumps({"sum":sum([2,4])}))'}
        elif label.startswith('audit'):
            value={'suitability':'sufficient','coverage':'complete','preserves_conditions':True,'findings':[]}
        else:raise AssertionError(label)
        if validator:validator(value)
        return value

class AnswerFirstTests(unittest.TestCase):
    def test_recovery_and_report_use_utf8_on_windows_non_utf8_locale(self):
        from code_harness.graph_feedback import build_report,save
        model=Model();model.answer=lambda *args,**kwargs:'答案：6 🧮'
        self.run_case(model=model,budgets={'web':0,'code':0})
        save(self.out/'config.json',{'provider':{'model':'fake'}})
        original=Path.read_text
        def legacy_locale(path,encoding=None,errors=None):
            return original(path,encoding=encoding or 'cp936',errors=errors)
        with patch.object(Path,'read_text',legacy_locale):
            result=self.flow.recover(RuntimeError('恢复测试'),QUESTION)
            save(self.out/'final_state.json',result)
            build_report(self.out)
        self.assertEqual(result['final']['answer'],'答案：6 🧮')
        self.assertEqual(result['outcome'],'answered_degraded')
        self.assertTrue((self.out/'REVIEW_LANGGRAPH.html').exists())

    def run_case(self,model=None,web=None,code=None,budgets=None):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name);self.model=model or Model();self.web=web or Web();self.code=code or Code()
        self.flow=FeedbackWorkflow(self.model,self.web,self.code,self.out,budgets)
        return self.flow.build().invoke({'question':dict(QUESTION)},{'recursion_limit':100})
    def test_no_tools_submits_initial_answer_without_extra_model_passes(self):
        result=self.run_case(budgets={'web':0,'code':0})
        self.assertEqual(result['final']['answer'],'6');self.assertEqual(result['answer_status'],'submitted')
        self.assertEqual(result['answer_quality'],'unverified');self.assertEqual(result['workflow_status'],'completed')
        self.assertEqual(len(self.model.answers),1);self.assertEqual(self.model.calls,[])
        self.assertTrue((self.out/'INITIAL_ANSWER.txt').exists());self.assertEqual(exit_code_for_outcome(result['outcome']),0)
    def test_initial_answer_is_durable_before_search_starts(self):
        class Checking(Web):
            def execute(inner,name,args):
                self.assertEqual(json.loads((self.out/'CANDIDATE.json').read_text())['candidate']['answer'],'6')
                return super().execute(name,args)
        result=self.run_case(web=Checking())
        self.assertEqual(result['answer_status'],'submitted')
        self.assertEqual(len(result['answer_history']),2)
    def test_search_transport_failure_keeps_candidate(self):
        result=self.run_case(web=Web(RuntimeError('Service rate limited')))
        self.assertEqual(result['final']['answer'],'6');self.assertEqual(result['outcome'],'answered_degraded')
        self.assertEqual(self.model.calls,[]);self.assertEqual(exit_code_for_outcome(result['outcome']),3)
    def test_missing_optional_web_key_does_not_block_initial_answer(self):
        from code_harness.graph_answer_first import DeferredWeb
        with patch.dict(os.environ,{},clear=True):
            result=self.run_case(web=DeferredWeb({'enabled':True,'api_key_env':'MISSING_WEB_KEY'}))
        self.assertEqual(result['final']['answer'],'6');self.assertEqual(result['outcome'],'answered_degraded')
    def test_docker_initialization_failure_occurs_after_draft_and_keeps_it(self):
        from code_harness.graph_answer_first import DeferredExecutor
        model=Model();model.code_only=True
        with patch('code_harness.executor.DockerExecutor',side_effect=RuntimeError('Docker unavailable')):
            result=self.run_case(model,code=DeferredExecutor({}),budgets={'web':0})
        self.assertEqual(result['final']['answer'],'6');self.assertEqual(result['outcome'],'answered_degraded')
    def test_planner_failure_and_revision_timeout_do_not_erase_answer(self):
        model=Model();model.fail_plan=True;model.fail_revision=True
        result=self.run_case(model)
        self.assertEqual(result['final']['answer'],'6');self.assertEqual(len(result['answer_history']),1)
        self.assertEqual(result['workflow_status'],'degraded');self.assertEqual(len(result['faults']),2)
    def test_failed_final_revision_retains_initial_text_exactly(self):
        model=Model();model.fail_revision=True
        result=self.run_case(model)
        self.assertEqual(result['final']['answer'],(self.out/'INITIAL_ANSWER.txt').read_text())
        self.assertEqual(json.loads((self.out/'CANDIDATE.json').read_text())['source'],'initial')
    def test_total_model_outage_does_not_invent_an_answer(self):
        model=Model();model.initial_failures=2
        result=self.run_case(model)
        self.assertIsNone(result['final']);self.assertEqual(result['outcome'],'failed_no_answer')
        self.assertEqual(self.web.calls,0);self.assertEqual(len(model.answers),2)
    def test_initial_retry_can_submit_after_transient_outage(self):
        model=Model();model.initial_failures=1
        result=self.run_case(model,budgets={'web':0,'code':0})
        self.assertEqual(result['final']['answer'],'6');self.assertEqual(result['outcome'],'answered_degraded')
    def test_import_only_code_is_blocked_without_losing_answer(self):
        model=Model();model.code_only=True;model.invalid_code=True
        result=self.run_case(model,budgets={'web':0})
        self.assertEqual(self.code.calls,0);self.assertEqual(result['final']['answer'],'6')
        self.assertEqual(result['outcome'],'answered_degraded')
    def test_observed_code_result_can_support_an_optional_revision(self):
        model=Model();model.code_only=True
        result=self.run_case(model,budgets={'web':0})
        self.assertEqual(self.code.calls,1);self.assertIn('code_01',result['tool_evidence'])
        self.assertEqual(result['answer_history'][0]['answer']['answer'],'6')
        self.assertEqual(result['answer_history'][-1]['source'],'revision')
        self.assertEqual(result['answer_quality'],'unverified')
    def test_executor_failure_does_not_discard_draft(self):
        model=Model();model.code_only=True
        result=self.run_case(model,code=Code(RuntimeError('Container unavailable')),budgets={'web':0})
        self.assertEqual(result['final']['answer'],'6');self.assertEqual(result['outcome'],'answered_degraded')
    def test_process_recovery_uses_saved_candidate_with_matching_inputs(self):
        self.run_case(budgets={'web':0,'code':0})
        state=json.loads((self.out/'latest_state.json').read_text());state['candidate_answer']=None
        (self.out/'latest_state.json').write_text(json.dumps(state))
        result=self.flow.recover(RuntimeError('Checkpoint failed'),QUESTION)
        self.assertEqual(result['final']['answer'],'6');self.assertEqual(result['workflow_status'],'degraded')
        with self.assertRaises(ValueError):self.flow.recover(RuntimeError('failure'),dict(QUESTION,text='different question'))

class TransportTests(unittest.TestCase):
    def test_overlong_complete_public_output_is_retained_without_truncating(self):
        class Opener:
            def open(self,request,timeout=None):return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':'A public answer that keeps repeating far past the configured limit.'},'finish_reason':'stop'}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_ANSWER_KEY':'not-real'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_ANSWER_KEY','max_tokens':1024,'max_public_answer_chars':40},d);model.provider.opener=Opener()
            actual=model.answer('draft','Answer',{})
            self.assertEqual(actual,'A public answer that keeps repeating far past the configured limit.')
            self.assertTrue((Path(d)/'model_calls/draft_attempt_1/answer_quality_warnings.json').exists())

    def test_private_analysis_markers_are_not_promoted_to_a_public_answer(self):
        class Opener:
            def open(self,request,timeout=None):return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':'<|inner_prefix|>internal<|inner_suffix|>6'},'finish_reason':'stop'}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_ANSWER_KEY':'not-real'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_ANSWER_KEY','max_tokens':1024},d);model.provider.opener=Opener()
            with self.assertRaises(ValueError):model.answer('draft','Answer',{})
            error=json.loads((Path(d)/'model_calls/draft_attempt_1/validation_error.json').read_text())
            self.assertIn('Private-analysis',error['error'])

    def test_field_guide_changes_prompt_without_weakening_schema_validation(self):
        class Opener:
            def __init__(self):self.requests=[]
            def open(self,request,timeout=None):
                payload=json.loads(request.data);self.requests.append(payload)
                result='{"value":"wrong"}' if len(self.requests)==1 else '{"value":"right"}'
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':result},'finish_reason':'stop'}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_ANSWER_KEY':'not-real'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_ANSWER_KEY','max_tokens':1024,'response_mode':'prompt_json','prompt_schema_style':'field_guide'},d)
            opener=Opener();model.provider.opener=opener
            value=model.call('decision','Return values',{},object_schema({'value':{'type':'string','enum':['right']}}))
            self.assertEqual(value['value'],'right');self.assertEqual(len(opener.requests),2)
            self.assertIn('Field/value requirements',opener.requests[0]['messages'][0]['content'])
            self.assertNotIn('"properties":',opener.requests[0]['messages'][0]['content'])
            self.assertEqual([m['role'] for m in opener.requests[1]['messages']],['system','user','user'])
            self.assertIn('fresh VALUE',opener.requests[1]['messages'][-1]['content'])

    def test_plain_answer_is_not_cut_at_a_json_prefix(self):
        class Opener:
            def open(self,request,timeout=None):
                payload=json.loads(request.data)
                self.payload=payload
                events=[{'choices':[{'delta':{'content':'{"value":6}'}}]},
                    {'choices':[{'delta':{'content':'\nThe committed answer is six.'},'finish_reason':'stop'}]}]
                return io.BytesIO(''.join('data: '+json.dumps(e)+'\n\n' for e in events).encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_ANSWER_KEY':'not-real'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_ANSWER_KEY','max_tokens':1024},d)
            opener=Opener();model.provider.opener=opener
            answer=model.answer('draft','Return a final answer',{})
            self.assertTrue(answer.endswith('six.'));self.assertNotIn('response_format',opener.payload)
            self.assertNotIn('matching this schema',opener.payload['messages'][0]['content'])
    def test_truncated_output_is_not_promoted_to_a_complete_answer(self):
        class Opener:
            def open(self,request,timeout=None):return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':'Maybe the answer is'},'finish_reason':'length'}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_ANSWER_KEY':'not-real'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_ANSWER_KEY','max_tokens':1024},d);model.provider.opener=Opener()
            with self.assertRaises(ValueError):model.answer('draft','Answer',{})
    def test_source_limit_is_visible_and_stream_repair_is_actionable(self):
        class Opener:
            def __init__(self):self.calls=[]
            def open(self,request,timeout=None):
                payload=json.loads(request.data);self.calls.append(payload)
                source='print("'+('x'*80)+'")' if len(self.calls)==1 else 'print(7)'
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':'```python\n'+source+'\n```'}}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_ANSWER_KEY':'not-real'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_ANSWER_KEY','max_tokens':1024},d)
            opener=Opener();model.provider.opener=opener
            value=model.call('source','Return code',{},object_schema({'language':string(20),'code':string(40)}),source_output=True)
            self.assertEqual(value['code'],'print(7)')
            self.assertIn('40 characters',opener.calls[0]['messages'][0]['content'])
            self.assertIn('maxLength 40',opener.calls[1]['messages'][-1]['content'])

if __name__=='__main__':unittest.main()
