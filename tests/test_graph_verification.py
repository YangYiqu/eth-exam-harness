"""Regression checks on generic arithmetic, sampling and uncertainty feedback."""
import tempfile
import unittest

from code_harness.graph_feedback import LegacyFeedbackWorkflow as FeedbackWorkflow
from code_harness.graph_verification import validate_observation_code, parse_observation, adequate_audit


class VerificationTests(unittest.TestCase):
    def test_literal_verdict_rejected_but_computed_json_allowed(self):
        for code in ['print("Correct answer: 4")','print("The output is the same for each execution.")']:
            with self.assertRaisesRegex(ValueError,'Prewritten'):
                validate_observation_code({'language':'python','code':code})
        validate_observation_code({'language':'python','code':'import json\nn=sum(range(7))\nprint(json.dumps({"sum":n}))'})

    def test_runtime_success_and_prose_do_not_establish_computed_observation(self):
        for result in [
            {'status':'completed','exit_code':0,'stdout':'Correct answer: 2'},
            {'status':'completed','exit_code':0,'stdout':'{"correct_answer":2}'},
            {'status':'completed','exit_code':0,'stdout':'{}'},
            {'status':'completed','exit_code':0,'stdout':'{"value":7}','truncated':True},
            {'status':'failed','exit_code':1,'stdout':'{"value":7}'}]:
            with self.assertRaises(ValueError):parse_observation(result)
        self.assertEqual(parse_observation({'status':'completed','exit_code':0,'stdout':'{"value":7}'}),{'value':7})

    def test_sample_cannot_establish_all_cases_even_if_model_calls_it_sufficient(self):
        audit={'suitability':'sufficient','coverage':'sample','preserves_conditions':True}
        self.assertFalse(adequate_audit(audit,{'scope':'all_cases'}))
        self.assertTrue(adequate_audit(audit,{'scope':'examples'}))
        audit.update(coverage='complete',preserves_conditions=False)
        self.assertFalse(adequate_audit(audit,{'scope':'all_cases'}))

    def test_code_context_excludes_prior_conclusions_and_preserves_full_goal(self):
        with tempfile.TemporaryDirectory() as d:
            flow=FeedbackWorkflow(None,None,None,d)
            data=flow.verification_payload({'question':{'text':'Calculate sum','image_data':['bytes']},
                'gaps':[{'id':'K7','question':'What is the sum?','missing':'prejudged outcome','status':'resolved'}],
                'action':{'target_gap_id':'K7','query':'exact calculation requirement','purpose':'compute'},
                'evidence':[],'final':{'answer':'prejudged outcome'}})
            self.assertNotIn('gaps',data);self.assertNotIn('final',data)
            self.assertNotIn('prejudged outcome',str(data))
            self.assertEqual(data['requested_verification']['query'],'exact calculation requirement')

    def test_uncertain_and_inconsistent_return_to_plan_with_bounded_retries(self):
        with tempfile.TemporaryDirectory() as d:
            flow=FeedbackWorkflow(None,None,None,d,{'replans':2})
            state={'question':{'text':'Calculate sum'},'gaps':[{'id':'K7','question':'What is sum?',
                'missing':'unproven closure','status':'resolved','supporting_ids':['E_old']}],
                'round':3,'code_count':1,'web_count':1,'no_new':0,'replans':0,'final':{'answer':'old'}}
            for verdict in ['uncertain','inconsistent']:
                state['consistency']={'verdict':verdict,'issues':[],'limitations':['Need complete domain']}
                self.assertEqual(flow.consistency_route(state),'replan')
            update=flow.replan(state)
            self.assertEqual(update['gaps'][0]['status'],'open')
            self.assertEqual(update['gaps'][0]['missing'],'What is sum?')
            self.assertEqual(update['gaps'][0]['supporting_ids'],[])
            self.assertEqual(update['final'],state['final'])
            self.assertEqual(flow.consistency_route(dict(state,replans=2)),'finish')
            self.assertEqual(flow.consistency_route(dict(state,code_count=8,web_count=6)),'finish')

    def test_contract_cannot_choose_sampling_for_a_universal_goal(self):
        class Model:
            def call(self,label,prompt,data,schema,validator,images):
                validator({'scope':'all_cases','method':'sampling','constraints':[{'source_quote':'All inputs','meaning':'All'}],
                    'domain':'All inputs','coverage_argument':'Try a few'})
        with tempfile.TemporaryDirectory() as d:
            flow=FeedbackWorkflow(Model(),None,None,d)
            state={'question':{'text':'All inputs'},'gaps':[],'action':{'purpose':'Count all'},'history':[],'round':1}
            result=flow.contract(state)
            self.assertEqual(result['action']['action'],'blocked')
            self.assertIn('Sampling',result['replan_feedback']['problem'])


if __name__=='__main__':unittest.main()
