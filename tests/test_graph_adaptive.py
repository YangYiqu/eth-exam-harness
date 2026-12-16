import json,tempfile,unittest
from pathlib import Path
from jsonschema import validate
from code_harness.graph_adaptive import AdaptiveWorkflow,validate_grounded

Q={'id':'unit','text':'Compute the sum of 2 and 4.','initial_query':'addition','image_data':[]}
class Model:
    config={'code_response_mode':'fenced_source'}
    def __init__(self):self.requests=[];self.code=False;self.audit_error=False;self.ground_uncertain=False;self.bad_read=False
    def answer(self,*args,**kw):return '6'
    def call(self,label,prompt,data,schema,validator=None,images=(),**kw):
        self.requests.append((label,data))
        if label.startswith('decide'):
            action='execute_code' if self.code and not data['tool_evidence'] and not data['replan_feedback'] else 'finish'
            value={'target_id':'unit','action':action,'query':'Compute the original operand sum' if action=='execute_code' else '', 'url_id':'',
                'working_conclusion':'The operand sum is six.','missing_information':'Need computed observation' if action=='execute_code' else '',
                'expected_information':'A computed sum' if action=='execute_code' else '', 'reason':'Check the calculation' if action=='execute_code' else 'No useful missing issue remains.','evidence_ids':[],'evidence_effect':'none'}
            if self.bad_read:value.update(action='web_read',query='new search text',url_id='U1',missing_information='unknown',expected_information='new detail')
        elif label.startswith('ground_inputs'):
            value={'kind':'calculation','status':'uncertain' if self.ground_uncertain else 'verified','data':{'numbers':[2,4],'requested_scope':'given_inputs'},'check_note':'Original operands checked.'}
        elif label.startswith('code_source'):value={'language':'python','code':'import json,sys\ndata=json.load(sys.stdin)\nprint(json.dumps({"sum":sum(data["numbers"])}))'}
        elif label.startswith('audit'):
            if self.audit_error:raise ValueError('Audit schema exhausted')
            value={'assessment':'useful','finding':'Uses original operands and computes sum 6.','limitation':'','next_action':'keep'}
        else:raise AssertionError(label)
        if label.startswith('decide_compact'):value={k:v for k,v in value.items() if k in schema['properties']}
        validate(value,schema)
        if validator:validator(value)
        return value
class Executor:
    def __init__(self):self.calls=[]
    def execute(self,call):
        self.calls.append(call)
        return {'status':'completed','exit_code':0,'stdout':json.dumps({'sum':6,'coverage':{'method':'exact_calculation','scope':'given_inputs','complete':True,'domain':'The given two numbers','basis':'Every provided operand is summed','limitations':[]}}),'stderr':'','truncated':False}
class Web:
    config={}
    def execute(self,*args):
        self.last_raw_response={'results':[{'url':'https://example.org/math','title':'Addition','raw_content':'Addition combines operands into their sum. '*20}]}
        return {'status':'completed'}

class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.out=Path(self.tmp.name)
        self.model=Model();self.executor=Executor();self.flow=AdaptiveWorkflow(self.model,Web(),self.executor,self.out,{'web':0})
    def state(self):
        s={'question':Q};s.update(self.flow.bootstrap(s));s.update(self.flow.draft(s));return s
    def test_public_reason_and_updated_conclusion_are_persisted(self):
        s=self.state();s.update(self.flow.decide(s))
        self.assertIn('six',s['working_conclusion']);self.assertEqual(len(s['decision_log']),1)
        self.assertTrue(s['action']['why_new']);self.assertEqual(s['action']['action'],'finish')
    def test_code_uses_grounded_runtime_stdin_and_registered_evidence(self):
        self.model.code=True;s=self.flow.build().invoke({'question':Q})
        self.assertEqual(len(self.executor.calls),1)
        self.assertEqual(json.loads(self.executor.calls[0]['stdin'])['numbers'],[2,4])
        self.assertTrue(s['tool_evidence']['code_01']['adequate_for_goal']);self.assertEqual(s['final']['answer'],'6')
    def test_result_review_format_failure_keeps_execution_and_saved_answer(self):
        self.model.code=True;self.model.audit_error=True;s=self.flow.build().invoke({'question':Q})
        self.assertEqual(len(self.executor.calls),1);self.assertEqual(s['outcome'],'answered_degraded')
        self.assertEqual(s['faults'][0]['stage'],'audit_protocol_error')
        self.assertEqual(s['replan_feedback']['stage'],'audit_protocol_error')
        self.assertTrue(s['preserve_candidate']);self.assertEqual(s['final']['answer'],'6')
    def test_uncertain_grounding_blocks_code_without_discarding_answer(self):
        self.model.code=True;self.model.ground_uncertain=True;s=self.flow.build().invoke({'question':Q})
        self.assertFalse(self.executor.calls);self.assertEqual(s['replan_feedback']['stage'],'input_grounding_uncertain')
        self.assertEqual(s['final']['answer'],'6')
    def test_body_already_fetched_is_not_an_eligible_read(self):
        folder=self.out/'tools/web_01';folder.mkdir(parents=True)
        (folder/'raw.json').write_text(json.dumps({'results':[{'url':'https://example.org/source','raw_content':'x'*800}]}))
        inventory=self.flow.inventory(self.state());self.assertEqual(inventory[0]['status'],'body_already_fetched')
    def test_invalid_url_is_filtered_before_a_tool_attempt(self):
        folder=self.out/'tools/web_01';folder.mkdir(parents=True)
        (folder/'raw.json').write_text(json.dumps({'results':[{'url':'http://127.0.0.1/local'}]}))
        self.assertEqual(self.flow.inventory(self.state())[0]['status'],'invalid_url')
    def test_read_with_search_query_is_rejected(self):
        self.flow.budgets['web']=6;self.model.bad_read=True
        folder=self.out/'tools/web_01';folder.mkdir(parents=True)
        (folder/'raw.json').write_text(json.dumps({'results':[{'url':'https://example.org/source','content':'a snippet'}]}))
        with self.assertRaisesRegex(ValueError,'query must be empty'):self.flow.decide(self.state())
    def test_capacity_and_increment_are_explicit_in_decision_input(self):
        s=self.state();s['evidence_delta']={'new_chars':0};self.flow.decide(s)
        payload=self.model.requests[-1][1]
        self.assertEqual(payload['remaining_evidence_chars'],12000);self.assertEqual(payload['evidence_delta']['new_chars'],0)
    def test_later_high_ranked_source_can_replace_low_ranked_old_text(self):
        s=self.state();self.flow.budgets['evidence_chars']=100
        s['evidence']=[{'passage_id':'old','hash':'old','text':'x'*90,'rank_score':1,'url':'https://example.org/old'}]
        self.flow.helper.clean=lambda state:{'candidates':[{'passage_id':'new','hash':'new','text':'y'*80,'rank_score':20,'url':'https://example.org/new'}]}
        result=self.flow.ingest(s)
        self.assertEqual(result['evidence_delta']['evicted_ids'],['old']);self.assertEqual(result['evidence'][0]['text'],'y'*80)
    def test_table_value_count_mismatch_is_rejected_without_question_specific_rules(self):
        data={'kind':'table','table_size':8,'declared_count':3,'keys':[0,3,5],'entries':[{'index':1,'value':0},{'index':2,'value':35}]}
        with self.assertRaises(ValueError):validate_grounded({'status':'verified','data_json':json.dumps(data)},Q)
    def test_table_checks_preserve_zero_and_key_set(self):
        data={'kind':'table','table_size':5,'declared_count':2,'keys':[0,9],'entries':[{'index':1,'value':0},{'index':4,'value':9}]}
        self.assertEqual(validate_grounded({'status':'verified','data_json':json.dumps(data)},Q),data)
        data['entries'][1]['value']=90
        with self.assertRaisesRegex(ValueError,'keys'):validate_grounded({'status':'verified','data_json':json.dumps(data)},Q)
    def test_graph_rejects_unknown_endpoint(self):
        with self.assertRaises(ValueError):validate_grounded({'status':'verified','data_json':json.dumps({'kind':'graph','nodes':['x'],'edges':[['x','z']]})},Q)

    def test_calculation_kind_cannot_bypass_structured_table_checks(self):
        with self.assertRaisesRegex(ValueError,'bypass table'):
            validate_grounded({'kind':'calculation','status':'verified','data':{'table_size':8,'final_table':[3,8]}},Q)
    def test_program_statement_order_must_match_original(self):
        with self.assertRaises(ValueError):validate_grounded({'status':'verified','data_json':json.dumps({'kind':'program','source':'invented();'})},Q)

    def test_duplicate_query_is_feedback_not_a_format_failure_or_network_call(self):
        original=self.model.call
        def repeated(label,prompt,data,schema,validator=None,images=(),**kwargs):
            value={'target_id':'unit','action':'web_search','query':'addition','url_id':'','working_conclusion':'Six is the working result.',
                'missing_information':'Check the calculation','expected_information':'Calculation method','reason':'Verify result','evidence_ids':[],'evidence_effect':'none'}
            if validator:validator(value)
            return value
        self.model.call=repeated;self.flow.budgets['web']=6;s=self.state();s['history']=[{'tool':'web_search','query':'addition'}]
        result=self.flow.decide(s)
        self.assertEqual(result['action']['action'],'replan');self.assertEqual(result['search_rejections'],1)
        self.assertEqual(self.flow.decision_route(dict(s,**result)),'decide');self.assertNotIn('faults',result)
        self.assertFalse((self.out/'tools').exists())

    def test_finish_can_disclose_unavailable_information(self):
        original=self.model.call
        def finished(label,prompt,data,schema,validator=None,images=(),**kwargs):
            value=original(label,prompt,data,schema,None,images,**kwargs)
            value['expected_information']='A stronger independent check is unavailable.'
            if validator:validator(value)
            return value
        self.model.call=finished
        self.assertEqual(self.flow.decide(self.state())['action']['action'],'finish')

    def test_compact_fallback_is_model_generated_and_explicitly_degraded(self):
        original=self.model.call
        def fail_then_compact(label,prompt,data,schema,validator=None,images=(),**kw):
            if not label.startswith('decide_compact'):raise ValueError('Primary format exhausted')
            value={'action':'finish','query':'','url_id':'','reason':'No remaining useful check.','working_conclusion':'The sum remains six.'}
            validate(value,schema)
            if validator:validator(value)
            return value
        self.model.call=fail_then_compact
        result=self.flow.decide(self.state())
        self.assertEqual(result['action']['planner_format'],'compact_fallback')
        self.assertEqual(result['faults'][0]['stage'],'decision_format_fallback')
        self.assertFalse(result['stop_tools']);self.assertNotIn('evidence_effect',result['decision_log'][0])
