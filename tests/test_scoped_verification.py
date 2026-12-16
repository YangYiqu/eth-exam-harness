import json,tempfile,unittest,io,os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from test_graph_adaptive import Model,Executor,Q
from code_harness.graph_adaptive import AdaptiveWorkflow
from code_harness.graph_feedback import StructuredModel,object_schema,string,validate_verification_code

class ScopedVerificationTests(unittest.TestCase):
    def flow(self,model,**budgets):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        executor=Executor();return AdaptiveWorkflow(model,None,executor,tmp.name,{'web':0,**budgets}),executor

    def test_transport_failure_stops_without_second_goal_or_answer_rewrite(self):
        for phase,stage in [('ground_inputs','input_grounding_transport_error'),('code_source','code_generation_transport_error')]:
            with self.subTest(phase=phase):
                class TimeoutModel(Model):
                    def __init__(self):super().__init__();self.code=True;self.answers=[]
                    def answer(self,label,*args,**kw):self.answers.append(label);return '6' if label.startswith('initial') else 'WRONG REWRITE'
                    def call(self,label,*args,**kw):
                        if label.startswith(phase):
                            self.requests.append((label,{}));raise TimeoutError('Synthetic continuous-generation deadline')
                        return super().call(label,*args,**kw)
                model=TimeoutModel();flow,executor=self.flow(model)
                result=flow.build().invoke({'question':Q})
                self.assertEqual(result['final']['answer'],'6');self.assertEqual(result['outcome'],'answered_degraded')
                self.assertEqual(result['faults'][0]['stage'],stage)
                self.assertTrue(result['code_disabled']);self.assertTrue(result['preserve_candidate'])
                self.assertFalse(executor.calls)
                self.assertEqual(len([n for n,d in model.requests if n.startswith(phase)]),1)
                self.assertEqual(len([n for n,d in model.requests if n.startswith('decide')]),1)
                self.assertEqual(model.answers,['initial_answer_1'])

    def test_one_goal_contract_reaches_generation_local_check_and_one_post_review(self):
        model=Model();model.code=True;flow,_=self.flow(model)
        result=flow.build().invoke({'question':Q})
        contracts=[d['verification_contract'] for n,d in model.requests if n.startswith(('ground_inputs','code_source','audit_'))]
        self.assertEqual(len(contracts),3)
        self.assertTrue(all(c==contracts[0] for c in contracts))
        self.assertEqual(contracts[0]['target_id'],'unit')
        self.assertEqual(contracts[0]['unresolved_issue'],'Need computed observation')
        reviews=[(n,d) for n,d in model.requests if n.startswith('audit_')]
        self.assertEqual(len(reviews),1)
        self.assertTrue(reviews[0][0].startswith('audit_after_execution'))
        self.assertEqual(reviews[0][1]['actual_tool_return']['exit_code'],0)
        self.assertEqual(result['final']['answer'],'6')
        self.assertTrue((flow.output/'local_code_check_00.json').exists())
        self.assertFalse(list(flow.output.glob('source_audit_*.json')))

    def test_sufficient_analysis_finishes_without_code_generation(self):
        model=Model();flow,executor=self.flow(model)
        result=flow.build().invoke({'question':Q})
        self.assertEqual(result['outcome'],'answered');self.assertFalse(executor.calls)
        self.assertFalse(any(n.startswith(('ground_inputs','code_source','audit_')) for n,d in model.requests))

    def test_local_rejection_prevents_execution_and_semantic_review(self):
        for source in ['import json,sys\n# TODO',
                       'import json,sys\nd=json.load(sys.stdin)\nprint(d["missing_key"])',
                       'import json,sys\nd=json.load(sys.stdin)\nprint("correct answer: 6")']:
            class Invalid(Model):
                def call(self,label,*args,**kw):
                    if label.startswith('code_source'):
                        return {'language':'python','code':source}
                    return super().call(label,*args,**kw)
            model=Invalid();model.code=True;flow,executor=self.flow(model)
            result=flow.build().invoke({'question':Q})
            self.assertFalse(executor.calls)
            self.assertFalse(any(n.startswith('audit_') for n,d in model.requests))
            self.assertEqual(result['final']['answer'],'6')

    def test_result_review_is_advisory_and_cannot_certify_invalid_or_limited_evidence(self):
        for assessment in ['limited','invalid']:
            class Reviewer(Model):
                def call(self,label,prompt,data,schema,*args,**kw):
                    if label.startswith('audit_after'):
                        self.requests.append((label,data))
                        return {'assessment':assessment,'finding':'An observation exists.',
                            'limitation':'Does not establish the requested check.','next_action':'keep'}
                    return super().call(label,prompt,data,schema,*args,**kw)
            model=Reviewer();model.code=True;flow,executor=self.flow(model)
            result=flow.build().invoke({'question':Q})
            self.assertEqual(len(executor.calls),1)
            evidence=result['tool_evidence']['code_01']
            self.assertFalse(evidence['adequate_for_goal'])
            self.assertEqual(evidence['audit']['result_review']['assessment'],assessment)
            self.assertEqual(result['final']['answer'],'6')

    def test_question_time_budget_is_shared_across_verifications_and_nodes(self):
        now=[0.];limits=[]
        class Timed(Model):
            def call(self,label,*args,**kw):
                limit=kw['timeout_seconds'];limits.append(limit)
                if limit<10:
                    now[0]+=limit;raise TimeoutError('Verification time exhausted')
                now[0]+=10
                return super().call(label,*args,**kw)
        model=Timed();flow,executor=self.flow(model,verification_seconds=55,verification_node_seconds=30)
        state={'question':Q};state.update(flow.bootstrap(state));state.update(flow.keep(state,'6','initial'))
        state['action']={'query':'Compute the original operand sum','purpose':'Compute one sum','target_gap_id':''}
        with patch('code_harness.graph_adaptive.time',SimpleNamespace(monotonic=lambda:now[0])):
            state.update(flow.code(state))
            self.assertEqual(state['verification_seconds_used'],30)
            state.update(flow.code(state))
        self.assertEqual(limits,[30,30,30,25,15,5])
        self.assertEqual(state['verification_seconds_used'],55)
        self.assertEqual(len(executor.calls),2);self.assertEqual(state['code_count'],2)
        self.assertTrue(state['preserve_candidate']);self.assertTrue(state['code_disabled'])

    def test_empty_budget_stops_before_any_model_request(self):
        model=Model();flow,executor=self.flow(model,verification_seconds=10)
        s={'question':Q};s.update(flow.bootstrap(s));s.update(flow.keep(s,'6','initial'))
        s.update(action={'query':'A single calculation'},verification_seconds_used=10)
        s.update(flow.code(s))
        self.assertFalse(model.requests);self.assertFalse(executor.calls)
        self.assertEqual(flow.terminal_route(s),'submit')

    def test_other_target_contract_is_rejected_before_extraction(self):
        model=Model();flow,_=self.flow(model)
        s={'question':Q};s.update(flow.bootstrap(s));s['action']={'query':'sum','verification_contract':{'target_id':'neighbor','minimal_goal':'sum'}}
        with self.assertRaisesRegex(ValueError,'requested target'):flow.code(s)
        self.assertFalse(model.requests)

    def test_format_retries_share_one_absolute_deadline(self):
        now=[0.];deadlines=[]
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_SCOPED_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_SCOPED_API_KEY','max_tokens':2048,'node_timeout_seconds':900},d)
            def complete(request,deadline):
                deadlines.append(deadline);now[0]+=3
                if now[0]>deadline:raise TimeoutError('Shared deadline')
                return {'choices':[{'finish_reason':'stop','message':{'content':'```python\nimport json\n```'}}]}
            model.provider.completion_request=complete
            with patch('code_harness.graph_feedback.time',SimpleNamespace(monotonic=lambda:now[0])):
                with self.assertRaises(TimeoutError):
                    model.call('budget','Program',{},object_schema({'language':string(20),'code':string(1000)}),
                        lambda v:validate_verification_code(dict(v,stdin='')),source_output=True,timeout_seconds=5)
            self.assertEqual(deadlines,[5,5])

if __name__=='__main__':unittest.main()
