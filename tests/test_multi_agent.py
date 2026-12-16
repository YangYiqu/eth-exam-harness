import copy,json,tempfile,threading,time,unittest
from pathlib import Path
from unittest.mock import patch
from code_harness.multi_agent import validate_config,consult_agents,make_packet
from code_harness.grounded_revision import revision_context,revise_with_sources
from code_harness.graph_light_filter import LightEvidenceWorkflow
from code_harness.matrix import counts,save
Q={'id':'example','input_mode':'text','text':'Compute the original stated quantity.'}
class MultiAgentTests(unittest.TestCase):
 def payload(self):return revision_context(Q,'DRAFT_SENTINEL',[{'passage_id':'E_actual','url':'https://example.org','text':'Original source text.'}])
 def test_disabled_is_zero_calls_and_creates_no_agent_directory(self):
  with tempfile.TemporaryDirectory() as d:
   result=consult_agents({},self.payload(),[],d,{},model_factory=lambda *a: self.fail('No construction when disabled'))
   self.assertFalse(result['enabled']);self.assertFalse((Path(d)/'multi_agent').exists())
 def test_invalid_configs_are_rejected(self):
  for value in [{'enabled':1},{'roles':['../escape']},{'roles':['critic','critic']},{'max_workers':0},{'timeout_seconds':float('nan')},{'api_key':'secret'},{'max_output_tokens':False}]:
   with self.subTest(value=value),self.assertRaises(ValueError):validate_config(value)
 def test_packets_hide_draft_from_independent_and_whitelist_fields(self):
  payload=self.payload();payload.update(rubric='RUBRIC_SENTINEL',grading_feedback='GRADER_SENTINEL');payload['source_passages'][0]['rubric']='NESTED_RUBRIC_SENTINEL'
  independent=make_packet(payload,'independent_solver',24000);critic=make_packet(payload,'critic',24000)
  self.assertNotIn('DRAFT_SENTINEL',json.dumps(independent));self.assertIn('DRAFT_SENTINEL',json.dumps(critic))
  for packet in [independent,critic]:
   self.assertNotIn('RUBRIC_SENTINEL',json.dumps(packet));self.assertNotIn('GRADER_SENTINEL',json.dumps(packet));self.assertNotIn('NESTED_RUBRIC_SENTINEL',json.dumps(packet))
   self.assertEqual(packet['source_passages'][0]['text'],'Original source text.')
 def test_explicit_verified_visual_text_does_not_promote_legacy_ocr(self):
  payload=self.payload();payload['question']={'id':'q','input_mode':'images_verified_text','target':{'label':'q'},'verified_text':'Explicitly checked original text','text':'LOSSY_OCR_SENTINEL'}
  packet=make_packet(payload,'independent_solver',24000)
  self.assertIn('Explicitly checked original text',json.dumps(packet));self.assertNotIn('LOSSY_OCR_SENTINEL',json.dumps(packet))
 def test_packet_limits_and_whole_source_omission_are_explicit(self):
  payload=self.payload();payload['source_passages'][0]['text']='x'*10000
  packet=make_packet(payload,'critic',4096)
  self.assertLessEqual(len(json.dumps(packet,ensure_ascii=False)),4096);self.assertEqual(packet['omitted_source_ids'],['E_actual'])
 def test_same_model_parallel_roles_separate_logs_exact_output_cap_and_no_tools(self):
  lock=threading.Lock();active=[0,0];requests=[]
  class Model:
   def __init__(self,config,folder):self.config=config;self.folder=folder
   def call(self,label,prompt,data,schema,**kw):
    with lock:active[0]+=1;active[1]=max(active);requests.append((self.config,copy.deepcopy(data),kw))
    time.sleep(.05)
    with lock:active[0]-=1
    save(self.folder/'model_calls/agent_proposal_attempt_1/wire_request.json',{'model':self.config['model']})
    return {'answer':'A public conclusion. '*120}
  with tempfile.TemporaryDirectory() as d:
   result=consult_agents({'model':'same-deployment','output_token_multiplier':4},self.payload(),['original-image'],d,{'enabled':True,'notes_chars_per_agent':400},model_factory=Model)
   self.assertEqual(len(result['notes']),2);self.assertEqual(active[1],2);self.assertFalse(result['failures'])
   for config,data,kw in requests:
    self.assertEqual(config['model'],'same-deployment');self.assertEqual(config['output_token_multiplier'],1);self.assertEqual(kw['max_attempts'],1);self.assertEqual(kw['images'],['original-image']);self.assertNotIn('tools',kw)
   self.assertTrue(all(len(n['conclusion'])<=400 for n in result['notes']))
   self.assertTrue((Path(d)/'multi_agent/critic/STATUS.json').exists());self.assertTrue((Path(d)/'multi_agent/independent_solver/STATUS.json').exists())
 def test_one_agent_failure_retains_other_note(self):
  class Model:
   def __init__(self,c,p):self.role=p.name
   def call(self,*args,**kw):
    if self.role=='critic':raise TimeoutError('budget')
    return {'answer':'Independent public answer'}
  with tempfile.TemporaryDirectory() as d:
   result=consult_agents({'model':'same'},self.payload(),[],d,{'enabled':True},model_factory=Model)
   self.assertEqual(len(result['notes']),1);self.assertEqual(result['failures'][0]['role'],'critic')
 def test_shared_deadline_bounds_wait_and_never_promotes_late_note(self):
  class Model:
   def __init__(self,*a):pass
   def call(self,*a,**kw):time.sleep(.12);return {'answer':'Late answer'}
  with tempfile.TemporaryDirectory() as d:
   start=time.monotonic();result=consult_agents({'model':'same'},self.payload(),[],d,{'enabled':True,'timeout_seconds':.02},model_factory=Model)
   self.assertLess(time.monotonic()-start,.1);self.assertFalse(result['notes']);self.assertEqual(len(result['failures']),2)
   time.sleep(.15)
   saved=json.loads((Path(d)/'multi_agent/SUMMARY.json').read_text());self.assertFalse(saved['notes'])
 def test_coordinator_receives_notes_as_opinions_not_final_answer_selection(self):
  observed={}
  class Model:
   def answer(self,label,prompt,data,images):observed.update(prompt=prompt,data=data);return 'Coordinator solution'
  value=revise_with_sources(Model(),Q,'Old draft',[],agent_notes=[{'role':'critic','conclusion':'Check a premise'}])
  self.assertEqual(value['answer'],'Coordinator solution');self.assertIn('not new evidence',observed['prompt']);self.assertIn('majority',observed['prompt']);self.assertIn('advisory_agent_notes',observed['data'])
 def test_enabled_can_revise_even_when_tools_find_no_evidence(self):
  class Model:pass
  with tempfile.TemporaryDirectory() as d:
   flow=LightEvidenceWorkflow(Model(),None,None,d,{'web':0,'code':0},multi_agent={'enabled':True})
   state={'candidate_answer':{'answer':'Saved'},'revision_attempted':False,'evidence':[],'tool_evidence':{}}
   self.assertTrue(flow.can_revise(state));state['revision_attempted']=True;self.assertFalse(flow.can_revise(state))
 def test_failed_agents_and_failed_coordinator_keep_original(self):
  class Model:
   config={'model':'same'}
   def answer(self,*a,**kw):raise TimeoutError('coordinator failure')
  with tempfile.TemporaryDirectory() as d:
   flow=LightEvidenceWorkflow(Model(),None,None,d,{'web':0,'code':0},multi_agent={'enabled':True})
   state={'question':Q};state.update(flow.bootstrap(state));state.update(flow.keep(state,'Original complete answer','initial'))
   result={'notes':[],'failures':[{'role':'critic','status':'failed'}]}
   with patch('code_harness.multi_agent.consult_agents',return_value=result):state.update(flow.revise(state))
   state.update(flow.submit(state));self.assertEqual(state['final']['answer'],'Original complete answer');self.assertEqual(state['outcome'],'answered_degraded')
 def test_agent_calls_are_included_in_total_model_requests(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);save(p/'attempts/001/model_calls/initial_answer_1_attempt_1/wire_request.json',{})
   for role in ['critic','independent_solver']:save(p/'attempts/001/multi_agent'/role/'model_calls/agent_proposal_attempt_1/wire_request.json',{})
   save(p/'attempts/001/multi_agent/SUMMARY.json',{'failures':[{'role':'critic'}]})
   result=counts(p);self.assertEqual(result['model_requests'],3);self.assertEqual(result['agent_model_requests'],2);self.assertEqual(result['agent_failures'],1)
 def test_langgraph_persists_advisory_audit_and_coordinator_answer(self):
  observed={}
  class Model:
   config={'model':'same'}
   def answer(self,label,prompt,data,images):
    if label.startswith('initial_answer'):return 'Original candidate'
    observed.update(data=data);return 'Final coordinator answer'
   def call(self,label,prompt,data,schema,validator=None,*args,**kw):
    if label=='claim_ledger_initial':value={'questions':[]}
    elif label.startswith('gap_decide'):value={'action':'finish','query':'','url_id':'','gap':'','expected_observation':'','reason':'Original argument sufficient'}
    elif label.startswith('stopping_review'):value={'verdict':'ready','issue':'','reason':'Conditions covered','useful_action':'none'}
    else:raise AssertionError(label)
    if validator:validator(value)
    return value
  with tempfile.TemporaryDirectory() as d:
   f=LightEvidenceWorkflow(Model(),None,None,d,{'web':0,'code':0},multi_agent={'enabled':True})
   advisory={'enabled':True,'notes':[{'role':'critic','conclusion':'A fallible opinion'}],'failures':[]}
   with patch('code_harness.multi_agent.consult_agents',return_value=advisory):state=f.build().invoke({'question':Q})
   self.assertEqual(state['final']['answer'],'Final coordinator answer');self.assertTrue(state['multi_agent_audit']['enabled'])
   self.assertIn('advisory_agent_notes',observed['data']);self.assertEqual(state['code_count'],0);self.assertEqual(state['web_count'],0)
 def test_direct_matrix_arm_stays_single_agent_when_option_enabled(self):
  from code_harness.matrix import work_solver,ANSWER_PROMPT
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);save(root/'question.json',{'id':'q','input_mode':'text','text':'Original question'})
   task={'folder':root/'direct/q','key':'direct/q','condition':'direct','exam_root':root,'job':{'id':'q','dependencies':[],'question_file':'question.json'},'model':{'provider':{'base_url':'https://example.org/v1','model':'same'}}}
   with patch.dict('os.environ',{'SWISSAI_API_KEY':'fixture'}),patch('code_harness.graph_feedback.StructuredModel.answer',return_value='Direct original answer'),patch('code_harness.multi_agent.consult_agents') as consult:
    result=work_solver(task,{'initial_answer_prompt':ANSWER_PROMPT,'multi_agent':{'enabled':True}})
   self.assertTrue(result['complete_response']);consult.assert_not_called()

 def test_advisory_transport_does_not_force_a_standalone_exam_solution(self):
  from code_harness.answer_contract import plain_text_instruction,EXAM_ANSWER_CONTRACT
  prompt=plain_text_instruction('Check this draft','agent_proposal',2000)
  self.assertNotIn(EXAM_ANSWER_CONTRACT,prompt);self.assertNotIn('Give one committed solution',prompt)
  self.assertIn('advisory check',prompt)

if __name__=='__main__':unittest.main()
