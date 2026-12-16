import io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from code_harness.runtime_contract import runtime_input,validate_program_interface
from code_harness.graph_adaptive import AdaptiveWorkflow
from code_harness.graph_feedback import StructuredModel
from code_harness.graph_evidence import EvidenceWorkflow
class EngineeringFixTests(unittest.TestCase):
 def check(self,code,data):return validate_program_interface({'language':'python','code':code},runtime_input(data))
 def test_missing_scientific_import_is_rejected_locally(self):
  for module in ['numpy','scipy','matplotlib']:
   with self.subTest(module=module),self.assertRaisesRegex(ValueError,'Unsupported Python import'):
    self.check('import json,sys\nimport '+module+'\nd=json.load(sys.stdin)\nprint(d)',{'x':2})
 def test_standard_library_program_remains_valid(self):
  self.check('import json,sys,math\nd=json.load(sys.stdin)\nprint(math.sqrt(float(d["x"])))',{'x':'4'})
 def test_nested_input_alias_is_checked(self):
  with self.assertRaisesRegex(ValueError,'nested stdin key'):
   self.check('import json,sys\nd=json.load(sys.stdin)\ngi=d["given_inputs"]\nprint(gi["domain"])',{'domain':'input','given_inputs':{'x':2}})
 def test_symbolic_and_unit_values_are_not_cast_as_numbers(self):
  for value in ['6°','lambda','value determined in previous part']:
   with self.subTest(value=value),self.assertRaisesRegex(ValueError,'symbolic/unit-bearing'):
    self.check('import json,sys\nd=json.load(sys.stdin)\nx=d["x"]\nprint(float(x))',{'x':value})
 def test_explicit_unit_parsing_is_allowed(self):
  self.check('import json,sys\nd=json.load(sys.stdin)\nprint(float(d["x"].removesuffix("°")))',{'x':'6°'})
 def test_dynamic_input_notation_is_not_evaluated_as_python(self):
  with self.assertRaisesRegex(ValueError,'Invalid dynamic input expression'):
   self.check('import json,sys\nd=json.load(sys.stdin)\nprint(eval(d["x"]))',{'x':'2/3 lambda'})
 def test_result_review_saves_full_explanation_and_bounds_context(self):
  finding='A computed observation. '*200;response={'assessment':'useful','finding':finding,'limitation':'','next_action':'keep'}
  class Opener:
   def open(self,request,timeout=None):
    event={'choices':[{'delta':{'content':json.dumps(response)},'finish_reason':'stop'}]}
    return io.BytesIO(('data: '+json.dumps(event)+'\n\ndata: [DONE]\n').encode())
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'TEST_FIX_KEY':'fixture'}):
   f=object.__new__(AdaptiveWorkflow);f.output=Path(tmp);f.model=StructuredModel({'base_url':'https://example.org/v1','model':'fixture','api_key_env':'TEST_FIX_KEY','max_tokens':4000},tmp);f.model.provider.opener=Opener()
   f.executor=None
   state={'question':{'id':'test','input_mode':'text','text':'Compute original value.'},'action':{'query':'Check original value'},'step':1}
   result=f.audit(state,'after_execution','print(4)',{'kind':'calculation','x':2},{'exit_code':0,'stdout':'4'})
   self.assertLessEqual(len(result['result_review']['finding']),2000)
   self.assertIn('Context excerpt only',result['result_review']['finding'])
   self.assertEqual(json.loads((Path(tmp)/'code_result_review_01.json').read_text())['finding'],finding)
 def test_halt_reason_reports_actual_stage_not_generic_timeout(self):
  f=object.__new__(AdaptiveWorkflow);f.fault=lambda s,stage,error,stop: {'faults':[{'stage':stage}]};f.record=lambda label,s,u:u
  r=f.halt_verification({},'audit_protocol_error',ValueError('bad format'))
  self.assertEqual(r['stop_reason'],'audit_protocol_error_preserved_candidate')
 def test_extra_check_questions_are_saved_without_losing_initial(self):
  class Model:
   def answer(self,*args):return 'Saved original solution'
   def call(self,label,prompt,data,schema,**kw):
    from jsonschema import validate
    value={'questions':['Check '+str(i) for i in range(8)]};validate(value,schema);return value
  with tempfile.TemporaryDirectory() as tmp:
   f=EvidenceWorkflow(Model(),None,None,tmp,{'web':0,'code':0});s={'question':{'id':'q','text':'Question','image_data':[]}};s.update(f.bootstrap(s));u=f.draft(s)
   self.assertEqual(len(u['claim_ledger']),4);self.assertNotIn('faults',u)
   self.assertEqual(len(json.loads((Path(tmp)/'CHECK_QUESTIONS_FULL.json').read_text())['questions']),8)
 def test_finish_discards_inapplicable_fields_without_new_answer(self):
  class Model:
   def call(self,label,prompt,data,schema,validator=None,*args,**kw):
    value={'action':'finish','query':'leftover query','url_id':'','gap':'','expected_observation':'leftover observation','reason':'Original calculation is sufficient'} if label.startswith('gap_decide') else {'verdict':'ready','issue':'','reason':'Original calculation covers the target','useful_action':'none'}
    from jsonschema import validate
    validate(value,schema)
    if validator:validator(value)
    return value
  with tempfile.TemporaryDirectory() as tmp:
   f=EvidenceWorkflow(Model(),None,None,tmp,{'web':0,'code':0});s={'question':{'id':'q','text':'Compute 2+4','image_data':[]}};s.update(f.bootstrap(s));s['candidate_answer']={'answer':'6'}
   update=f.decide(s)
   self.assertEqual(update['action']['action'],'finish');self.assertEqual(update['action']['query'],'');self.assertEqual(update['action']['expected_observation'],'')

 def test_public_modules_can_be_imported_in_fresh_processes(self):
  import subprocess,sys
  for first in ['graph_light_filter','graph_evidence','graph_adaptive','graph_feedback']:
   script='from code_harness import '+first+'; from code_harness.graph_feedback import FeedbackWorkflow,LegacyFeedbackWorkflow; from code_harness.graph_light_filter import LightEvidenceWorkflow; assert FeedbackWorkflow is LightEvidenceWorkflow'
   result=subprocess.run([sys.executable,'-c',script],capture_output=True,text=True,timeout=20)
   self.assertEqual(result.returncode,0,result.stderr)

if __name__=='__main__':unittest.main()
