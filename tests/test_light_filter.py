import copy,io,json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from code_harness.graph_feedback import StructuredModel,OutputBudgetExceeded,object_schema,string,FeedbackWorkflow
from code_harness.graph_light_filter import LightEvidenceWorkflow,preselect,checked_assessments

def passages(n=6):
    return [{'passage_id':f'P{i}','text':f'Knowledge passage {i} '+('x'*50),'hash':f'h{i}','url':f'https://example.org/{i//2}','title':'Method'} for i in range(n)]

class Model:
    def __init__(self,fail_large=False):self.calls=[];self.fail_large=fail_large
    def call(self,label,prompt,data,schema,**kw):
        batch=data['passages'];self.calls.append((copy.deepcopy(batch),kw,copy.deepcopy(data)))
        if self.fail_large and len(batch)>3:raise OutputBudgetExceeded(label,{'completion_tokens':8192})
        return {'assessments':[{'passage_id':p['passage_id'],'decision':'keep','reason':'Useful general method'} for p in batch]}

class LightFilterTests(unittest.TestCase):
    def flow(self,model,items=None,**budgets):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        flow=LightEvidenceWorkflow(model,None,None,temp.name,budgets)
        flow.helper.clean=lambda s:{'candidates':items if items is not None else passages()}
        state={'question':{'id':'probe','text':'Original task','initial_query':'retrieval cue','image_data':[]}}
        state.update(flow.bootstrap(state));state['round']=1;state['latest_tool']={'query':'retrieval cue'}
        state['candidate_answer']={'answer':'Saved answer'}
        return flow,state
    def test_default_is_light(self):self.assertIs(FeedbackWorkflow,LightEvidenceWorkflow)
    def test_preselection_honors_source_count_char_and_duplicate_limits(self):
        p=passages(10);kept,audit=preselect(p,{'h0'},4,300,1)
        self.assertLessEqual(len(kept),4);self.assertLessEqual(sum(len(x['text']) for x in kept),300)
        self.assertEqual(len({x['url'] for x in kept}),len(kept));self.assertNotIn('h0',{x['hash'] for x in kept})
        self.assertEqual(len(audit),10)
    def test_budget_exhaustion_splits_6_into_3_and_3_without_original_retry(self):
        m=Model(True);f,s=self.flow(m);u=f.ingest(s)
        self.assertEqual([len(b) for b,_,_ in m.calls],[6,3,3])
        self.assertEqual(len(u['evidence']),6);self.assertEqual(u['filter_calls_used'],3)
        self.assertFalse(u.get('faults'));self.assertEqual(u['light_filter_audit']['attempts'][0]['next_batch_sizes'],[3,3])
        self.assertTrue(all(k['max_attempts']==1 and not k['retry_on_output_limit'] and k['max_output_tokens']==8192 for _,k,_ in m.calls))
        self.assertTrue(all('question' not in data and 'claims' not in data and 'candidate' not in data and not kw.get('images') for _,kw,data in m.calls))
    def test_max_calls_bounds_shrink_and_preserves_initial(self):
        m=Model(True);f,s=self.flow(m,filter_max_calls=2);u=f.ingest(s);s.update(u)
        self.assertEqual([len(b) for b,_,_ in m.calls],[6,3]);self.assertEqual(len(u['evidence']),3)
        self.assertTrue(u['filter_budget_exhausted']);self.assertEqual(s['candidate_answer']['answer'],'Saved answer')
        self.assertEqual(u['faults'][0]['stage'],'light_filter_incomplete')
    def test_single_item_failure_is_not_retried(self):
        class Fail(Model):
            def call(self,label,*args,**kw):self.calls.append(label);raise OutputBudgetExceeded(label)
        m=Fail();f,s=self.flow(m,items=passages(1));u=f.ingest(s)
        self.assertEqual(len(m.calls),1);self.assertEqual(u['evidence'],[]);self.assertEqual(len(u['light_filter_audit']['unassessed']),1)
    def test_cumulative_time_budget_not_reset_per_batch(self):
        now=[0.]
        class Slow(Model):
            def call(self,label,prompt,data,schema,**kw):
                result=super().call(label,prompt,data,schema,**kw);now[0]+=30;return result
        m=Slow(True);f,s=self.flow(m,filter_seconds=35)
        with patch('code_harness.graph_light_filter.time',SimpleNamespace(monotonic=lambda:now[0])):u=f.ingest(s)
        self.assertTrue(u['filter_budget_exhausted']);self.assertEqual(u['filter_seconds_used'],60)
        self.assertEqual([len(b) for b,_,_ in m.calls],[6,3,3])
        self.assertEqual(m.calls[-1][1]['timeout_seconds'],5)
    def test_zero_filter_time_makes_no_model_call(self):
        m=Model();f,s=self.flow(m,filter_seconds=0);u=f.ingest(s)
        self.assertFalse(m.calls);self.assertTrue(u['filter_budget_exhausted'])
    def test_individual_invalid_ids_do_not_drop_valid_item(self):
        a=[{'passage_id':'fake','decision':'keep','reason':'bad id'},{'passage_id':'P0','decision':'keep','reason':'Useful method'}]
        valid,bad=checked_assessments(passages(1),a)
        self.assertIn('P0',valid);self.assertEqual(bad[0]['problem'],'unknown_id')
    def test_long_audit_reason_does_not_discard_a_valid_classification(self):
        reason='FPGA use models and applications, relevant to finding a poor fit and modifying design.'
        valid,bad=checked_assessments(passages(1),[{'passage_id':'P0','decision':'keep','reason':reason}])
        self.assertFalse(bad);self.assertEqual(valid['P0']['decision'],'keep')
        self.assertLessEqual(len(valid['P0']['reason']),80);self.assertTrue(valid['P0']['reason_shortened'])
        class Verbose(Model):
            def call(self,label,prompt,data,schema,**kw):return {'assessments':[{'passage_id':'P0','decision':'keep','reason':reason}]}
        f,s=self.flow(Verbose(),items=passages(1));u=f.ingest(s)
        self.assertEqual(len(u['evidence']),1)
        audit=json.loads(next((f.output/'filter_explanations').glob('*.json')).read_text())
        self.assertEqual(audit['items'][0]['reason'],reason)
        self.assertNotIn('faults',u)
    def test_retained_source_text_is_unchanged(self):
        m=Model();original=passages(2);f,s=self.flow(m,items=original);u=f.ingest(s)
        self.assertEqual([p['text'] for p in u['evidence']],[p['text'] for p in original])
        self.assertEqual(u['evidence'][0]['assessment']['assessment_kind'],'relevance_only_not_verified')
    def test_transport_failure_does_not_expand_into_more_requests(self):
        class Failed(Model):
            def call(self,label,*args,**kwargs):self.calls.append(label);raise RuntimeError('Synthetic service failure')
        m=Failed();f,s=self.flow(m);u=f.ingest(s)
        self.assertEqual(len(m.calls),1);self.assertEqual(u['evidence'],[])
    def test_native_length_is_reported_without_format_retry(self):
        class Opener:
            def __init__(self):self.calls=[]
            def open(self,req,timeout=None):
                self.calls.append(json.loads(req.data))
                event={'choices':[{'delta':{},'finish_reason':'length'}],'usage':{'completion_tokens':64,'completion_tokens_details':{'reasoning_tokens':64}}}
                return io.BytesIO(('data: '+json.dumps(event)+'\n\ndata: [DONE]\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_LIGHT_KEY':'fixture'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'fixture','api_key_env':'TEST_LIGHT_KEY','max_tokens':4096},d)
            opener=Opener();model.provider.opener=opener
            with self.assertRaises(OutputBudgetExceeded):model.call('evidence_filter_light','JSON',{},object_schema({'x':string(20)}),max_output_tokens=64,max_attempts=1,retry_on_output_limit=False)
            self.assertEqual(len(opener.calls),1);self.assertEqual(opener.calls[0]['max_tokens'],64)
            self.assertTrue((Path(d)/'model_calls/evidence_filter_light_attempt_1/budget_exhaustion.json').exists())

if __name__=='__main__':unittest.main()
