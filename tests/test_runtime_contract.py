import copy,json,subprocess,sys,tempfile,unittest
from pathlib import Path
from test_graph_adaptive import Model,Q
from code_harness.graph_adaptive import AdaptiveWorkflow,validate_grounded
from code_harness.runtime_contract import runtime_input,validate_program_interface,coverage_assessment,computed_fields

GOOD='''import json,sys
data=json.load(sys.stdin)
print(json.dumps({"observations":{"value":sum(data["numbers"])},"coverage":{"method":"exact_calculation","scope":"given_inputs","complete":True,"domain":"The provided operands","basis":"All input numbers are summed","limitations":[]}}))
'''
BAD='''import json,sys
data=json.load(sys.stdin)
key="_".join(["verified","input"])
print(json.dumps({"value":sum(data[key]["numbers"])}))
'''

class PythonExecutor:
    def __init__(self):self.calls=[]
    def execute(self,call):
        self.calls.append(copy.deepcopy(call))
        result=subprocess.run([sys.executable,'-I','-c',call['code']],input=call['stdin'],capture_output=True,text=True,timeout=5)
        return {'status':'completed' if result.returncode==0 else 'execution_error','exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr,'truncated':False}

class RepairModel(Model):
    def __init__(self,repeat=False,first_bad=True):
        super().__init__();self.code=True;self.repeat=repeat;self.first_bad=first_bad
    def call(self,label,prompt,data,schema,validator=None,images=(),**kw):
        if label.startswith('code_source'):
            self.requests.append((label,copy.deepcopy(data)))
            code=BAD if self.repeat or self.first_bad and 'repair_context' not in data else GOOD
            value={'language':'python','code':code}
            if validator:validator(value)
            return value
        return super().call(label,prompt,data,schema,validator,images,**kw)

class ContractTests(unittest.TestCase):
    def test_python_imports_follow_the_selected_runtime(self):
        data = {'numbers': [1, 3]}
        program = {'language': 'python', 'code':
                   'import json, sys\nimport numpy as np\nprint(np.sum(json.load(sys.stdin)["numbers"]))'}
        with self.assertRaisesRegex(ValueError, 'Unsupported Python import'):
            validate_program_interface(program, runtime_input(data))
        contract = runtime_input(data, ('numpy',))
        self.assertEqual(contract['runtime_environment']['preinstalled_python_packages'], ['numpy'])
        validate_program_interface(program, contract)

    def test_flat_contract_preserves_unicode_zero_and_types(self):
        obj={'kind':'mapping','entries':[{'key':'字','value':0}]}
        contract=runtime_input(obj)
        self.assertEqual(json.loads(contract['stdin_json']),obj)
        self.assertEqual(contract['stdin_root_keys'],['kind','entries'])
        self.assertNotIn('verified_input',contract['stdin_schema']['properties'])
        self.assertEqual(contract,runtime_input(copy.deepcopy(obj)))
    def test_literal_unknown_root_access_is_rejected_before_execution(self):
        contract=runtime_input({'numbers':[1,3]})
        for source in ['data=json.load(sys.stdin)\nprint(data["verified_input"])',
                       'def main():\n data=json.loads(sys.stdin.read())\n print(data["values"])']:
            with self.assertRaisesRegex(ValueError,'Unknown stdin root key'):
                validate_program_interface({'language':'python','code':source},contract)
        with self.assertRaisesRegex(ValueError,'must read'):
            validate_program_interface({'language':'python','code':'import json\nprint(json.dumps({"value":4}))'},contract)
    def test_interface_analysis_respects_aliases_rebinding_and_scopes(self):
        contract=runtime_input({'numbers':[1]})
        with self.assertRaises(ValueError):validate_program_interface({'language':'python','code':'data=json.load(sys.stdin)\nalias=data\nprint(alias["absent"])'},contract)
        for code in ['data=json.load(sys.stdin)\ndata={"other":2}\nprint(data["other"])',
                     'data=json.load(sys.stdin)\ndata["added"]=2\nprint(data["added"])',
                     'data=json.load(sys.stdin)\nprint([data["other"] for data in []])',
                     'data=json.load(sys.stdin)\ndef f(data):\n print(data["other"])\nprint(data["numbers"])']:
            validate_program_interface({'language':'python','code':code},contract)
    def test_split_and_buffer_stdin_reading_is_not_rejected_as_constant_output(self):
        contract=runtime_input({'numbers':[1]})
        for code in ['raw=sys.stdin.read()\ndata=json.loads(raw)\nprint(data["numbers"])',
                     'data=json.loads(sys.stdin.buffer.read())\nprint(data["numbers"])']:
            validate_program_interface({'language':'python','code':code},contract)
    def test_mapping_labels_are_not_required_to_equal_frequencies(self):
        value={'kind':'mapping','status':'verified','data':{'entries':[{'key':'a','value':1},{'key':'b','value':7}]}}
        self.assertEqual(validate_grounded(value,Q)['entries'][1]['value'],7)
        value['data']['entries'].append({'key':'a','value':9})
        with self.assertRaisesRegex(ValueError,'unique'):validate_grounded(value,Q)
    def test_array_indices_do_not_become_hash_keys(self):
        value={'kind':'array','status':'verified','data':{'values':[8,6,5,3,2,4,1,7],'intermediate_values':[1,6,5,3,2,4,8,7]}}
        self.assertEqual(validate_grounded(value,Q)['values'][0],8)
    def test_full_hash_slots_normalize_explicit_blanks_without_losing_zero(self):
        value={'kind':'hash_table','status':'verified','data':{'table_size':4,'declared_count':2,'keys':[0,9],
            'entries':[{'index':0,'value':None},{'index':1,'value':0},{'index':2,'value':None},{'index':3,'value':9}]}}
        original=copy.deepcopy(value)
        result=validate_grounded(value,Q)
        self.assertEqual(result['entries'],[{'index':1,'value':0},{'index':3,'value':9}])
        self.assertEqual(result['empty_indices'],[0,2]);self.assertEqual(value,original)
        value['data']['empty_indices']=[1]
        with self.assertRaisesRegex(ValueError,'both occupied'):validate_grounded(value,Q)
    def test_null_inserted_key_is_not_silently_removed(self):
        value={'kind':'hash_table','status':'verified','data':{'table_size':2,'declared_count':1,'keys':[None],'entries':[{'index':0,'value':None}]}}
        self.assertEqual(validate_grounded(value,Q)['entries'],value['data']['entries'])
    def test_symbolic_weighted_edges_keep_associations(self):
        value={'kind':'graph','status':'verified','data':{'nodes':['x','y'],'edges':[{'from':'x','to':'y','weight':'a'}]}}
        self.assertEqual(validate_grounded(value,Q)['edges'][0]['weight'],'a')
        value['data']['edge_weights']=[1,2,3]
        with self.assertRaisesRegex(ValueError,'one-to-one'):validate_grounded(value,Q)
    def test_sample_claim_is_limited_even_when_declared_complete(self):
        obs={'coverage':{'method':'sampling','scope':'all_cases','complete':True}}
        self.assertEqual(coverage_assessment(obs,{'requested_scope':'all_cases'})['status'],'limited')
        old={'coverage':'The program verifies the formula.','limitations':'Uses fixed values for a, b and c.'}
        self.assertFalse(coverage_assessment(old,{'requested_scope':'all_cases'})['permits_model_checked_evidence'])
    def test_scope_and_method_must_match_and_never_certify_proof(self):
        obs=json.loads(subprocess.run([sys.executable,'-I','-c',GOOD],input='{"numbers":[2,3]}',capture_output=True,text=True,check=True).stdout)
        exact=coverage_assessment(obs,{'requested_scope':'given_inputs'})
        self.assertTrue(exact['permits_model_checked_evidence']);self.assertFalse(exact['independent_proof'])
        self.assertFalse(coverage_assessment(obs,{'requested_scope':'all_cases'})['permits_model_checked_evidence'])
        self.assertFalse(coverage_assessment(obs,{})['permits_model_checked_evidence'])
    def test_flat_and_nested_computed_fields_preserve_the_same_observation(self):
        coverage={'method':'exact_calculation','scope':'given_inputs','complete':True,'domain':'Given values','basis':'All values computed','limitations':[]}
        for observation in [{'value':8,'coverage':coverage},{'observations':{'value':8},'coverage':coverage},
                            {'observations':{'value':8,'coverage':coverage}}]:
            self.assertEqual(computed_fields(observation)['value'],8)
            self.assertTrue(coverage_assessment(observation,{'requested_scope':'given_inputs'})['permits_model_checked_evidence'])
    def test_given_input_scope_notes_are_not_treated_as_missing_coverage(self):
        observation={'coverage':{'method':'exact_calculation','scope':'given_inputs','complete':True,'domain':'Given integer list','basis':'Every provided integer is included with exact arithmetic',
            'limitations':['Only claims the result for the supplied inputs, not every possible list.','No sampling or approximation was used.']}}
        result=coverage_assessment(observation,{'requested_scope':'given_inputs'})
        self.assertTrue(result['permits_model_checked_evidence']);self.assertFalse(result['independent_proof'])
        self.assertEqual(result['declared_limitations'],observation['coverage']['limitations'])
    def test_general_claim_with_uncovered_cases_stays_limited(self):
        observation={'coverage':{'method':'symbolic','scope':'all_cases','complete':True,'domain':'All parameter values','basis':'Symbolic argument','limitations':[],'uncovered_cases':['n=0 has not been checked']}}
        result=coverage_assessment(observation,{'requested_scope':'all_cases'})
        self.assertFalse(result['permits_model_checked_evidence']);self.assertEqual(result['status'],'limited')
    def test_finite_enumeration_can_exclude_other_unrequested_graphs(self):
        observation={'coverage':{'method':'exhaustive','scope':'all_cases','complete':True,'domain':'Every ordering of this given graph','basis':'Enumerates all permutations of the given vertices','limitations':['Does not claim results for other graphs.'],'uncovered_cases':[]}}
        result=coverage_assessment(observation,{'requested_scope':'all_cases'})
        self.assertTrue(result['permits_model_checked_evidence']);self.assertTrue(result['limitations_require_semantic_review']);self.assertFalse(result['independent_proof'])
    def test_structured_missing_coverage_fields_report_the_actual_gap(self):
        result=coverage_assessment({'coverage':{'method':'exact_calculation','scope':'given_inputs','complete':True,'limitations':[]}},{'requested_scope':'given_inputs'})
        self.assertFalse(result['permits_model_checked_evidence']);self.assertIn('domain',result['reason'])

class RuntimeFlowTests(unittest.TestCase):
    def run_flow(self,model,code_budget=3,step_budget=8):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        executor=PythonExecutor();flow=AdaptiveWorkflow(model,None,executor,tmp.name,{'web':0,'code':code_budget,'steps':step_budget})
        final=flow.build().invoke({'question':Q})
        return final,executor,Path(tmp.name)
    def test_real_runtime_failure_repairs_once_with_exact_diagnostics(self):
        model=RepairModel();final,executor,out=self.run_flow(model)
        self.assertEqual(len(executor.calls),2);self.assertEqual(final['code_count'],2)
        self.assertEqual(executor.calls[0]['stdin'],executor.calls[1]['stdin'])
        generated=[d for n,d in model.requests if n.startswith('code_source')]
        repair=generated[1]['repair_context']
        self.assertEqual(repair['failed_program']['code'],BAD)
        self.assertIn("KeyError: 'verified_input'",repair['actual_tool_return']['stderr'])
        self.assertEqual(repair['stdin_json'],executor.calls[0]['stdin'])
        self.assertEqual(final['faults'][0]['stage'],'runtime_input_error')
        self.assertTrue(final['tool_evidence']['code_02']['adequate_for_goal'])
        self.assertEqual(final['final']['answer'],'6')
        self.assertTrue((out/'tools/code_01/adequacy.json').exists())
        self.assertFalse(any(n.startswith('audit_after') and d['actual_tool_return']['exit_code']!=0 for n,d in model.requests))
    def test_repeated_error_disables_code_without_discarding_candidate(self):
        final,executor,_=self.run_flow(RepairModel(repeat=True))
        self.assertEqual(len(executor.calls),2);self.assertTrue(final['code_disabled'])
        self.assertEqual(final['final']['answer'],'6')
        self.assertEqual(len([f for f in final['faults'] if f['stage']=='runtime_input_error']),2)
        self.assertFalse(any(t['adequate_for_goal'] for t in final['tool_evidence'].values()))
    def test_repair_respects_remaining_execution_and_step_budgets(self):
        for codes,steps in [(1,8),(3,1)]:
            with self.subTest(code_budget=codes,step_budget=steps):
                final,executor,_=self.run_flow(RepairModel(),codes,steps)
                self.assertEqual(len(executor.calls),1);self.assertTrue(final['code_disabled'])
    def test_generation_audits_and_executor_share_identical_stdin(self):
        model=RepairModel(first_bad=False);final,executor,_=self.run_flow(model)
        self.assertEqual(len(executor.calls),1)
        for label,data in model.requests:
            if label.startswith(('code_source','audit_')):
                self.assertEqual(data['stdin_json'],executor.calls[0]['stdin'],label)
                self.assertNotIn('verified_input',data)
        self.assertEqual(final['code_count'],1)
    def test_samples_cannot_be_promoted_by_a_passing_model_audit(self):
        class Sampling(RepairModel):
            def call(self,label,prompt,data,schema,validator=None,images=(),**kw):
                if label.startswith('code_source'):
                    self.requests.append((label,copy.deepcopy(data)))
                    value={'language':'python','code':GOOD.replace('exact_calculation','sampling')}
                    if validator:validator(value)
                    return value
                value=super().call(label,prompt,data,schema,validator,images,**kw)
                if label.startswith('audit_before'):value['coverage']='limited'
                return value
        final,_,_=self.run_flow(Sampling(first_bad=False))
        item=final['tool_evidence']['code_01']
        self.assertTrue(item['has_observation']);self.assertEqual(item['audit']['verdict'],'pass')
        self.assertFalse(item['adequate_for_goal']);self.assertEqual(item['coverage_assessment']['status'],'limited')
        self.assertIsNotNone(final['final'])
    def test_after_execution_transport_failure_keeps_journalled_tool_and_answer(self):
        class NetworkFailure(RepairModel):
            def call(self,label,*args,**kwargs):
                if label.startswith('audit_after'):raise TimeoutError('Synthetic review timeout')
                return super().call(label,*args,**kwargs)
        final,executor,out=self.run_flow(NetworkFailure(first_bad=False))
        self.assertEqual(final['code_count'],1);self.assertEqual(len(executor.calls),1)
        self.assertTrue(final['tool_evidence']['code_01']['has_observation'])
        self.assertFalse(final['tool_evidence']['code_01']['adequate_for_goal'])
        self.assertEqual(final['faults'][0]['stage'],'audit_transport_error')
        self.assertEqual(final['final']['answer'],'6')
    def test_cached_or_injected_program_is_rechecked_even_if_adapter_skips_validator(self):
        class Unchecked(RepairModel):
            def call(self,label,prompt,data,schema,validator=None,images=(),**kw):
                if label.startswith('code_source'):
                    return {'language':'python','code':'import json,sys\ndata=json.load(sys.stdin)\nprint(sum(data["verified_input"]["numbers"]))'}
                return super().call(label,prompt,data,schema,validator,images,**kw)
        final,executor,_=self.run_flow(Unchecked())
        self.assertFalse(executor.calls);self.assertEqual(final['faults'][0]['stage'],'code_generation_failed')
        self.assertIsNotNone(final['final'])
    def test_non_json_observation_is_repaired_with_actual_stdout(self):
        class PlainNumber(RepairModel):
            def call(self,label,prompt,data,schema,validator=None,images=(),**kw):
                if label.startswith('code_source') and 'repair_context' not in data:
                    self.requests.append((label,copy.deepcopy(data)))
                    value={'language':'python','code':'import json,sys\ndata=json.load(sys.stdin)\nprint(sum(data["numbers"]))'}
                    if validator:validator(value)
                    return value
                return super().call(label,prompt,data,schema,validator,images,**kw)
        model=PlainNumber();final,executor,_=self.run_flow(model)
        self.assertEqual(len(executor.calls),2)
        self.assertEqual(final['faults'][0]['stage'],'observation_parse_error')
        repair=next(d['repair_context'] for n,d in model.requests if n.startswith('code_source') and 'repair_context' in d)
        self.assertEqual(repair['actual_tool_return']['stdout'].strip(),'6')
        self.assertTrue(final['tool_evidence']['code_02']['adequate_for_goal'])
