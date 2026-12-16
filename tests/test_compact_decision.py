import json,tempfile,unittest
from pathlib import Path
from jsonschema import validate
from code_harness.graph_feedback import FeedbackWorkflow,LegacyFeedbackWorkflow


class Web:
    def __init__(self):self.calls=[]
    def execute(self,name,args):
        self.calls.append((name,args))
        body=('A useful source statement for '+args.get('query',args.get('url',''))+'. ')*8
        self.last_raw_response={'results':[{'title':'A reference','url':'https://example.org/'+str(len(self.calls)),'raw_content':body}]}
        return {'status':'completed','results':self.last_raw_response['results']}


class Model:
    def __init__(self):self.schemas=[]
    def answer(self,label,*args):return 'An initial solution' if label.startswith('initial') else 'A complete updated exam solution'
    def call(self,label,prompt,data,schema,validator=None,images=(),**kw):
        if label=='claim_ledger_initial':v={'questions':['Which boundary condition matters?']}
        elif label.startswith('evidence_filter_light'):
            v={'assessments':[{'passage_id':p['passage_id'],'decision':'keep','reason':'Addresses the needed condition'} for p in data['passages']]}
        elif label.startswith('gap_decide'):
            self.schemas.append(schema)
            more=label.endswith('01')
            v={'action':'web_search' if more else 'finish','query':'specific boundary condition applicability of the alternative method' if more else '',
               'url_id':'','gap':'A boundary condition is unresolved' if more else '',
               'expected_observation':'A statement of the applicable boundary' if more else '',
               'reason':('The first source is insufficient. '*35) if more else 'The second source covers the original boundary'}
        elif label.startswith('stopping_review'):v={'verdict':'ready','issue':'','reason':'Concrete source conditions cover the target','useful_action':'none'}
        elif label=='source_reading':v={'answer':'Public evidence notes'}
        else:raise AssertionError(label)
        validate(v,schema)
        if validator:validator(v)
        return v


class CompactDecisionTests(unittest.TestCase):
    def test_real_graph_dispatches_followup_search_from_compact_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            web=Web();model=Model();flow=FeedbackWorkflow(model,web,None,directory)
            state=flow.build().invoke({'question':{'id':'x','text':'A task about an alternative method','initial_query':'original task initial search','image_data':[]}})
            self.assertEqual(len(web.calls),2)
            self.assertEqual(state['web_count'],2)
            self.assertEqual(state['outcome'],'answered')
            self.assertEqual(state['stopping_status'],'ready')
            self.assertEqual(state['final']['answer'],'A complete updated exam solution')
            self.assertEqual(set(model.schemas[0]['properties']),{'action','query','url_id','gap','expected_observation','reason'})
            intent=json.loads((Path(directory)/'tools/web_02/intent.json').read_text())
            self.assertEqual(intent['why_new'],'A boundary condition is unresolved')
            self.assertEqual(intent['purpose'],'A statement of the applicable boundary')
            self.assertEqual(state['claim_ledger'][0]['semantic_status'],'unverified_check_question')

    def test_legacy_adapter_accepts_older_action_without_audit_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            web=Web();flow=LegacyFeedbackWorkflow(None,web,None,directory)
            state={'question':{'id':'x','text':'Original question'},'action':{'action':'web_search','query':'a concrete new query','reason':'Check the missing premise'},
                'web_count':1,'round':1,'history':[],'gaps':[]}
            result=flow.retrieve(state)
            self.assertEqual(result['web_count'],2)
            self.assertEqual(len(web.calls),1)
            intent=json.loads((Path(directory)/'tools/web_02/intent.json').read_text())
            self.assertEqual(intent['why_new'],'Check the missing premise')

    def test_web_read_also_derives_missing_audit_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            web=Web();flow=LegacyFeedbackWorkflow(None,web,None,directory)
            state={'question':{'id':'x','text':'Original question'},'action':{'action':'web_read','url':'https://example.org/body','gap':'Need the missing body'},
                'web_count':1,'round':1,'history':[],'gaps':[]}
            result=flow.retrieve(state)
            self.assertEqual(result['web_count'],2)
            self.assertEqual(web.calls[0][0],'web_read')
            intent=json.loads((Path(directory)/'tools/web_02/intent.json').read_text())
            self.assertEqual(intent['why_new'],'Need the missing body')

    def test_failed_decision_is_degraded_not_normal_completion(self):
        class Broken(Model):
            def call(self,label,*args,**kwargs):
                if label.startswith('gap_decide'):raise ValueError('Invalid decision response')
                return super().call(label,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            web=Web();flow=FeedbackWorkflow(Broken(),web,None,directory)
            state=flow.build().invoke({'question':{'id':'x','text':'Original question','initial_query':'initial search','image_data':[]}})
            self.assertEqual(state['outcome'],'answered_degraded')
            self.assertEqual(len(web.calls),1)
            self.assertTrue(state['final']['answer'])
            self.assertTrue(any(f['stage']=='decide' for f in state['faults']))

if __name__=='__main__':unittest.main()
