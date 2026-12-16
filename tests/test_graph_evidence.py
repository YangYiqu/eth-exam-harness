import tempfile,unittest
from code_harness.graph_feedback import FeedbackWorkflow
from code_harness.graph_evidence import EvidenceWorkflow,select_assessed,validate_claims

def claim():
    return {'id':'C1','assertion':'The given operands sum to six','status':'established','basis':'original_argument',
        'argument':'2 + 4 = 6','evidence_ids':[],'countercheck':'Both operands are positive integers; no sign or missing operand ambiguity.'}

class Model:
    def __init__(self,reject=False):self.reject=reject;self.calls=[]
    def answer(self,*args,**kwargs):return '6'
    def call(self,label,prompt,data,schema,validator=None,images=(),**kwargs):
        self.calls.append(label)
        if label=='claim_ledger_initial':v={'questions':['Do the given operands sum to six?']}
        elif label.startswith('gap_decide'):
            v={'action':'finish','query':'','url_id':'','gap':'',
               'expected_observation':'','reason':'Direct arithmetic suffices'}
        elif label.startswith('stopping_review'):
            v={'verdict':'needs_verification' if self.reject else 'ready','issue':'Check the arithmetic' if self.reject else '',
               'reason':'Public arithmetic argument','useful_action':'execute_code' if self.reject else 'none'}
        else:raise AssertionError(label)
        if validator:validator(v)
        return v

class EvidenceTests(unittest.TestCase):
    def test_default_workflow_uses_evidence_checks(self):self.assertTrue(issubclass(FeedbackWorkflow,EvidenceWorkflow))
    def test_unknown_reference_and_unverified_established_claim_rejected(self):
        for change in [{'evidence_ids':['fake']},{'basis':'unverified'}]:
            with self.assertRaises(ValueError):validate_claims([dict(claim(),**change)],set())
    def test_individual_filter_keeps_contradiction_despite_other_bad_ids(self):
        p={'passage_id':'P1','hash':'abc','text':'A contradicting factual source','url':'https://example.org','title':'Source'}
        a={'passage_id':'P1','claim_id':'C1','keep':True,'role':'contradicts','condition_match':'compatible','reason':'Tests original premise'}
        kept,audit=select_assessed([p],[dict(a,passage_id='wrong'),a],{'C1'},1000)
        self.assertEqual(len(kept),1);self.assertEqual(kept[0]['text'],p['text']);self.assertEqual(audit[0]['rejection'],'unknown_passage')
    def test_changed_conditions_and_unassessed_passages_not_kept(self):
        p={'passage_id':'P1','hash':'abc','text':'Text','url':'https://example.org','title':'Source'}
        a={'passage_id':'P1','claim_id':'C1','keep':True,'role':'supports','condition_match':'changed','reason':'Different inputs'}
        self.assertEqual(select_assessed([p],[a],{'C1'},1000)[0],[])
        self.assertEqual(select_assessed([p],[],{'C1'},1000)[1][0]['rejection'],'not_assessed')
    def test_sufficient_argument_can_finish_without_tools(self):
        with tempfile.TemporaryDirectory() as d:
            m=Model();f=EvidenceWorkflow(m,None,None,d)
            s=f.build().invoke({'question':{'id':'unit','text':'Compute 2+4','image_data':[]}})
            self.assertEqual(s['final']['answer'],'6');self.assertEqual(s['outcome'],'answered')
            self.assertEqual(s['stopping_status'],'ready');self.assertEqual(len(s['claim_ledger']),1)
    def test_repeated_stop_rejection_terminates_uncertain_with_answer(self):
        with tempfile.TemporaryDirectory() as d:
            f=EvidenceWorkflow(Model(True),None,object(),d)
            s=f.build().invoke({'question':{'id':'unit','text':'Compute 2+4','image_data':[]}})
            self.assertEqual(s['finish_rejections'],2);self.assertEqual(s['stopping_status'],'uncertain')
            self.assertEqual(s['final']['answer'],'6');self.assertEqual(s['code_count'],0)

if __name__=='__main__':unittest.main()
