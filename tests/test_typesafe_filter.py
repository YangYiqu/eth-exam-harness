import copy,io,json,math,os,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from types import SimpleNamespace
from code_harness.typesafe_filter import TypeSafeFilter,validate_config,request_body,decode_response
from code_harness.graph_feedback import FeedbackWorkflow
from code_harness.graph_light_filter import LightEvidenceWorkflow
from code_harness.matrix import counts,credentials
from test_light_filter import Model,passages

def response(ids=('P0','P1','P2')):
    ps=[{'keep':.95,'drop':.03,'uncertain':.02},{'keep':.02,'drop':.96,'uncertain':.02},{'keep':.55,'drop':.25,'uncertain':.2}]
    return {'model':'jev-1.14.0','usage':{'input_tokens':100,'output_tokens':40},'answers':{
        p:{'type':'choice','choice':max(ps[i%3],key=ps[i%3].get),'probabilities':ps[i%3], 'confidence':.8}
        for i,p in enumerate(ids)}}

class Opener:
    def __init__(self,value=None,error=None):self.value=value or response();self.error=error;self.requests=[]
    def open(self,req,timeout=None):
        self.requests.append(req)
        if self.error:raise self.error
        return io.BytesIO(json.dumps(self.value).encode())

class TypeSafeTests(unittest.TestCase):
    def test_settings_require_env_reference_and_valid_thresholds(self):
        self.assertEqual(validate_config()['backend'],'solver')
        for bad in [{'api_key':'secret'},{'backend':'unknown'},{'keep_probability':.5},{'drop_probability':float('nan')},
                    {'timeout_seconds':True},{'api_key_env':'INVALID-NAME'},{'fallback_to_solver':1},{'model':'unknown'}]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):validate_config(bad)

    def test_payload_contains_only_retrieval_focus_and_original_passages(self):
        items=passages(1);items[0].update(rubric='PRIVATE_RUBRIC',answer='PRIVATE_ANSWER',image_data=['PRIVATE_IMAGE'])
        request=request_body(validate_config({'backend':'typesafe'}),'Need a method',items)
        text=json.dumps(request)
        for sentinel in ['PRIVATE_RUBRIC','PRIVATE_ANSWER','PRIVATE_IMAGE']:self.assertNotIn(sentinel,text)
        self.assertEqual(request['state']['passages'][0]['text'],items[0]['text'])
        self.assertEqual(set(request['questions']),{'P0'})
        with self.assertRaises(ValueError):request_body(validate_config(),'cue',items+items)

    def test_choices_and_probability_routing_are_distinct(self):
        value=decode_response(response(),passages(3),validate_config({'backend':'typesafe'}))
        self.assertEqual([x['decision'] for x in value['assessments']],['keep','drop','uncertain'])
        self.assertEqual(value['_filter_audit']['routes']['P2']['choice'],'keep')
        self.assertTrue(all(len(x['reason'])<=80 for x in value['assessments']))

    def test_invalid_item_does_not_discard_valid_items_and_unknown_ids_are_ignored(self):
        raw=response();raw['answers']['P1']['probabilities']['drop']=float('nan');raw['answers']['FAKE']=raw['answers']['P0']
        value=decode_response(raw,passages(3),validate_config())
        self.assertEqual([x['passage_id'] for x in value['assessments']],['P0','P2'])
        self.assertEqual(value['_filter_audit']['invalid_items'][0]['passage_id'],'P1')
        self.assertEqual(value['_filter_audit']['unexpected_answer_count'],1)

    def test_invalid_distribution_or_choice_is_not_accepted(self):
        for probabilities,choice in [({'keep':.9,'drop':.9,'uncertain':.9},'keep'),({'keep':.9,'drop':.05,'uncertain':.05},'drop')]:
            raw=response(('P0',));raw['answers']['P0'].update(probabilities=probabilities,choice=choice)
            self.assertFalse(decode_response(raw,passages(1),validate_config())['assessments'])

    def test_http_call_is_cached_bound_and_never_logs_credentials(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_TYPESAFE_KEY':'FIXTURE_TYPESAFE_SECRET'}):
            f=TypeSafeFilter({'backend':'typesafe','api_key_env':'TEST_TYPESAFE_KEY'},d);opener=Opener();f.opener=opener
            value=f.assess('batch','retrieval cue',passages(3),2)
            self.assertEqual(len(opener.requests),1)
            self.assertEqual(opener.requests[0].full_url,'https://api.typesafe.ai/v1/systemone')
            self.assertEqual(opener.requests[0].get_header('Authorization'),'Bearer FIXTURE_TYPESAFE_SECRET')
            cached=f.assess('batch','retrieval cue',passages(3),2)
            self.assertTrue(cached['_filter_audit']['cached_response']);self.assertEqual(len(opener.requests),1)
            with self.assertRaises(ValueError):f.assess('batch','different cue',passages(3),2)
            logs=''.join(p.read_text() for p in Path(d).rglob('*.json'))
            self.assertNotIn('FIXTURE_TYPESAFE_SECRET',logs)
            self.assertEqual(json.loads((Path(d)/'filter_calls/batch/STATUS.json').read_text())['usage']['input_tokens'],100)

    def test_failed_http_is_not_replayed_and_preserves_status(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_TYPESAFE_KEY':'fixture'}):
            f=TypeSafeFilter({'backend':'typesafe','api_key_env':'TEST_TYPESAFE_KEY'},d)
            f.opener=Opener(error=HTTPError('https://api.typesafe.ai/v1/systemone',429,'limited',{},None))
            with self.assertRaises(RuntimeError):f.assess('batch','cue',passages(1),2)
            with self.assertRaises(RuntimeError):f.assess('batch','cue',passages(1),2)
            self.assertEqual(len(f.opener.requests),1)
            status=json.loads((Path(d)/'filter_calls/batch/STATUS.json').read_text())
            self.assertEqual(status['http_status'],429)

    def test_missing_key_is_deferred_and_counted_without_fabricating_rpc(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
            f=TypeSafeFilter({'backend':'typesafe'},d);f.opener=Opener()
            with self.assertRaises(RuntimeError):f.assess('batch','cue',passages(1),2)
            self.assertFalse(f.opener.requests);self.assertFalse((Path(d)/'filter_calls/batch/intent.json').exists())

    def test_absolute_client_deadline_bounds_a_stalled_request(self):
        class Slow:
            def open(self,*args,**kwargs):time.sleep(.3);return io.BytesIO(b'{}')
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_TYPESAFE_KEY':'fixture'}):
            f=TypeSafeFilter({'backend':'typesafe','api_key_env':'TEST_TYPESAFE_KEY','timeout_seconds':.03},d);f.opener=Slow()
            start=time.monotonic()
            with self.assertRaises(TimeoutError):f.assess('batch','cue',passages(1),2)
            self.assertLess(time.monotonic()-start,.25)

    def test_repeated_explicit_env_files_do_not_override_existing_values(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
            a=Path(d)/'a.env';b=Path(d)/'b.env';a.write_text('TEST_A=one\n');b.write_text('TEST_B=two\nTEST_A=changed\n')
            credentials([a,b]);self.assertEqual(os.environ['TEST_A'],'one');self.assertEqual(os.environ['TEST_B'],'two')

class WorkflowTests(unittest.TestCase):
    def flow(self,**budgets):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);model=Model()
        f=LightEvidenceWorkflow(model,None,None,tmp.name,budgets,evidence_filter={'backend':'typesafe'})
        f.helper.clean=lambda s:{'candidates':passages(3)}
        state={'question':{'id':'q','text':'Question','initial_query':'retrieval cue','image_data':[]}}
        state.update(f.bootstrap(state));state.update(round=1,latest_tool={'query':'cue'},candidate_answer={'answer':'Saved answer'})
        return f,state,model

    def test_only_uncertain_items_reach_solver_and_confident_text_is_preserved(self):
        f,s,m=self.flow()
        value=decode_response(response(),passages(3),f.filter_config)
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',return_value=value):u=f.ingest(s)
        self.assertEqual([[p['passage_id'] for p in b] for b,kw,data in m.calls],[['P2']])
        self.assertEqual(u['filter_calls_used'],2)
        self.assertEqual([a['backend'] for a in u['light_filter_audit']['attempts']],['typesafe','solver'])
        self.assertEqual([p['origin_id'] for p in u['evidence']],['P0','P2'])
        self.assertEqual(u['evidence'][0]['text'],passages(3)[0]['text'])
        self.assertNotIn('rubric',json.dumps(m.calls));self.assertEqual(s['candidate_answer']['answer'],'Saved answer')

    def test_service_error_falls_back_once_within_same_budget(self):
        f,s,m=self.flow()
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',side_effect=RuntimeError('service failed')):u=f.ingest(s)
        self.assertEqual(len(m.calls),1);self.assertEqual(u['filter_calls_used'],2);self.assertEqual(len(u['evidence']),3)
        self.assertEqual(u['light_filter_audit']['attempts'][0]['fallback_reason'],'transport_error')

    def test_primary_cap_reserves_independent_fallback_budget(self):
        f,s,m=self.flow(filter_max_calls=1)
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',return_value=decode_response(response(),passages(3),f.filter_config)):u=f.ingest(s)
        self.assertEqual(len(m.calls),1);self.assertEqual(len(u['evidence']),2)
        self.assertEqual(u['filter_primary_calls_used'],1);self.assertEqual(u['filter_fallback_calls_used'],1)
        self.assertTrue(u['filter_budget_exhausted']);self.assertFalse(u['light_filter_audit']['unassessed'])

    def test_four_rounds_have_four_primary_and_four_fallback_slots(self):
        f,s,m=self.flow()
        def uncertain(label,focus,batch,seconds):return {'assessments':[{'passage_id':p['passage_id'],'decision':'uncertain','reason':'Needs review'} for p in batch]}
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',side_effect=uncertain) as primary:
            for i in range(4):
                items=passages(1);items[0].update(passage_id='P'+str(i),hash='unique'+str(i))
                f.helper.clean=lambda state,items=items:{'candidates':items};s['round']=i+1;s.update(f.ingest(s))
        self.assertEqual(primary.call_count,4);self.assertEqual(len(m.calls),4)
        self.assertEqual(s['filter_calls_used'],8);self.assertEqual(s['filter_primary_calls_used'],4);self.assertEqual(s['filter_fallback_calls_used'],4)
        self.assertFalse(s['light_filter_audit']['unassessed'])

    def test_fallback_exhaustion_does_not_block_later_confident_primary(self):
        f,s,m=self.flow(filter_fallback_max_calls=1)
        uncertain={'assessments':[{'passage_id':p['passage_id'],'decision':'uncertain','reason':'Review'} for p in passages(3)]}
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',return_value=uncertain):s.update(f.ingest(s))
        self.assertFalse(s['filter_budget_exhausted'])
        item=passages(1)[0];item.update(passage_id='NEW',hash='new')
        f.helper.clean=lambda state:{'candidates':[item]};s['round']=2
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',return_value={'assessments':[{'passage_id':'NEW','decision':'keep','reason':'Relevant'}]}):u=f.ingest(s)
        self.assertTrue(any(p['origin_id']=='NEW' for p in u['evidence']));self.assertEqual(u['filter_fallback_calls_used'],1)

    def test_fallback_can_be_disabled_explicitly(self):
        f,s,m=self.flow();f.filter_config['fallback_to_solver']=False
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',return_value=decode_response(response(),passages(3),f.filter_config)):u=f.ingest(s)
        self.assertFalse(m.calls);self.assertEqual(u['filter_calls_used'],1)
        self.assertEqual(len(u['evidence']),1)

    def test_solver_auth_failure_keeps_confident_items_and_records_status(self):
        f,s,m=self.flow();error=HTTPError('https://example.org/v1/chat/completions',401,'unauthorized',{},None)
        self.addCleanup(error.close)
        def reject(*args,**kwargs):raise error
        m.call=reject
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',return_value=decode_response(response(),passages(3),f.filter_config)):u=f.ingest(s)
        self.assertEqual(u['light_filter_audit']['attempts'][1]['http_status'],401)
        self.assertEqual([p['origin_id'] for p in u['evidence']],['P0'])
        self.assertIn('P2',u['light_filter_audit']['unassessed'])
        self.assertEqual(s['candidate_answer']['answer'],'Saved answer')

    def test_valid_items_survive_one_malformed_answer(self):
        f,s,m=self.flow();raw=response();raw['answers'].pop('P1')
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',return_value=decode_response(raw,passages(3),f.filter_config)):u=f.ingest(s)
        self.assertEqual([p['passage_id'] for p in m.calls[0][0]],['P1','P2'])
        self.assertEqual(len(u['evidence']),3)

    def test_typesafe_and_solver_share_cumulative_time_budget(self):
        f,s,m=self.flow(filter_seconds=10);now=[0.]
        def assess(*args):now[0]+=9;return decode_response(response(),passages(3),f.filter_config)
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',side_effect=assess),patch('code_harness.graph_light_filter.time',SimpleNamespace(monotonic=lambda:now[0])):u=f.ingest(s)
        self.assertEqual(m.calls[0][1]['timeout_seconds'],1)
        self.assertEqual(u['filter_calls_used'],2)

    def test_followup_uses_current_search_goal_instead_of_stale_initial_query(self):
        f,s,m=self.flow();s['action']={'action':'web_search','query':'A targeted new gap'}
        with patch('code_harness.typesafe_filter.TypeSafeFilter.assess',return_value=decode_response(response(),passages(3),f.filter_config)) as call:f.ingest(s)
        self.assertEqual(call.call_args.args[1],'A targeted new gap')

    def test_example_validates_and_legacy_filter_remains_default(self):
        from code_harness.web import validate_config as validate_web
        example=json.loads((Path(__file__).parents[1]/'examples/config.graph.typesafe.json').read_text())
        self.assertEqual(validate_config(example['evidence_filter'])['backend'],'typesafe')
        validate_web(example['web'])
        f,s,m=self.flow();legacy=LightEvidenceWorkflow(m,None,None,f.output)
        self.assertEqual(legacy.filter_config['backend'],'solver')

    def test_matrix_counts_typesafe_separately_from_solver_generations(self):
        with tempfile.TemporaryDirectory() as d:
            from code_harness.matrix_prepare import save
            root=Path(d)
            save(root/'attempts/001/filter_calls/a/intent.json',{})
            save(root/'attempts/001/filter_calls/a/STATUS.json',{'status':'completed'})
            save(root/'attempts/001/filter_calls/b/intent.json',{})
            save(root/'attempts/001/filter_calls/b/STATUS.json',{'status':'failed'})
            v=counts(root);self.assertEqual(v['typesafe_filter_calls'],2);self.assertEqual(v['typesafe_filter_failed'],1)
            self.assertEqual(v['model_requests'],0)

if __name__=='__main__':unittest.main()
