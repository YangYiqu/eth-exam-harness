import copy,hashlib,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from code_harness.matrix import work_solver,save,sha,ANSWER_PROMPT,all_tasks
from code_harness.initial_replay import load_baseline,validate_config
class CodeOnlyTests(unittest.TestCase):
 def setup_case(self,base,complete=True):
  source=base/'baseline';root=base/'run';exam=root/'exams/e';exam.mkdir(parents=True)
  save(exam/'question.json',{'id':'a','input_mode':'text','text':'Original question'})
  (exam/'source').mkdir();(exam/'source/questions.pdf').write_bytes(b'original question source')
  (source/'exams/e/source').mkdir(parents=True);(source/'exams/e/source/questions.pdf').write_bytes(b'original question source')
  provider={'base_url':'https://example.org/v1','model':'same-model','api_key_env':'TEST_CODE_KEY'}
  save(source/'CONFIG.json',{'models':[{'id':'m','provider':provider}]})
  save(source/'FROZEN_SUBMISSIONS.json',{'e/m/direct/a':{'answer':'Original committed answer' if complete else '', 'submitted':complete,'complete_response':complete},'e/m/direct/prev':{'answer':'Prior baseline answer','submitted':True,'complete_response':True}})
  folder=source/'answers/e/m/direct/a';save(folder/'RUN_STATE.json',{'attempt':1});save(folder/'attempts/001/OWN_PREVIOUS_ANSWERS.json',{'prev':{'answer':'LOCKED_PRIOR','submitted':True,'complete_response':True}})
  config={'initial_answer_prompt':ANSWER_PROMPT,'web':{'enabled':False},'executor':{},'budgets':{'web':6,'code':8},'multi_agent':{'enabled':False},'baseline_replay':{'root':'../baseline','frozen_sha256':sha(source/'FROZEN_SUBMISSIONS.json'),'config_sha256':sha(source/'CONFIG.json')}}
  task={'key':'e/m/code_only/a','folder':root/'answers/e/m/code_only/a','condition':'code_only','exam_root':exam,'job':{'id':'a','dependencies':['prev'],'question_file':'question.json'},'model':{'id':'m','provider':provider}}
  return task,config,source
 def test_seeded_code_only_has_no_initial_generation_or_web(self):
  observed={}
  class Flow:
   def __init__(self,model,web,executor,out,budgets,**kwargs):self.model=model;observed.update(web=web,budgets=budgets,kwargs=kwargs)
   def build(self,cp):return self
   def invoke(self,state,options):return {'answer_status':'submitted','final':{'answer':self.model.answer('initial_answer_1','ignored',{})},'outcome':'answered','faults':[]}
  with tempfile.TemporaryDirectory() as d:
   task,config,source=self.setup_case(Path(d))
   with patch.dict(os.environ,{'TEST_CODE_KEY':'fixture'}),patch('code_harness.graph_feedback.FeedbackWorkflow',Flow),patch('code_harness.graph_feedback.StructuredModel.call',side_effect=AssertionError('Unexpected model request')),patch('code_harness.graph_feedback.build_report'):
    result=work_solver(task,config)
   self.assertTrue(result['complete_response']);self.assertIsNone(observed['web']);self.assertEqual(observed['budgets']['web'],0);self.assertEqual(config['budgets']['web'],6)
   self.assertEqual((task['folder']/'answer.txt').read_text(),'Original committed answer')
   own=json.loads((task['folder']/'attempts/001/OWN_PREVIOUS_ANSWERS.json').read_text());self.assertEqual(own['prev']['answer'],'LOCKED_PRIOR')
   self.assertTrue(json.loads((task['folder']/'attempts/001/INITIAL_REPLAY.json').read_text())['seeded'])
 def test_incomplete_baseline_is_never_promoted_as_initial(self):
  with tempfile.TemporaryDirectory() as d:
   task,config,_=self.setup_case(Path(d),False);replay=load_baseline(task,config)
   self.assertIsNone(replay['initial_answer']);self.assertFalse(replay['submission']['complete_response'])
 def test_deployment_and_question_mismatches_are_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   task,config,_=self.setup_case(Path(d));wrong=copy.deepcopy(task);wrong['model']['provider']['model']='other'
   with self.assertRaisesRegex(ValueError,'deployment'):load_baseline(wrong,config)
   (task['exam_root']/'source/questions.pdf').write_bytes(b'changed source')
   with self.assertRaisesRegex(ValueError,'question PDF'):load_baseline(task,config)
 def test_frozen_hash_checked_before_replay(self):
  with tempfile.TemporaryDirectory() as d:
   task,config,source=self.setup_case(Path(d));(source/'FROZEN_SUBMISSIONS.json').write_text('{}')
   with self.assertRaisesRegex(ValueError,'changed'):load_baseline(task,config)
 def test_replay_is_not_applied_to_direct_arm(self):
  with tempfile.TemporaryDirectory() as d:
   task,config,_=self.setup_case(Path(d));task['condition']='direct';self.assertIsNone(load_baseline(task,config))
 def test_new_task_labels_are_code_only(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);save(root/'exams/e/JOBS.json',[{'id':'a','dependencies':[]}])
   tasks=all_tasks(root,{'conditions':['direct','code_only'],'exams':[{'id':'e'}],'models':[{'id':'m'}]})
   self.assertEqual([t['condition'] for t in tasks],['direct','code_only'])
