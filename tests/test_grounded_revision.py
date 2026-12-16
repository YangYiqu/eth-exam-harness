import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from code_harness.grounded_revision import revision_context,revise_with_sources,check_note_ids,READING_PROMPT,REVISION_PROMPT


class GroundedRevisionTests(unittest.TestCase):
    def question(self):return {'id':'x','input_mode':'images','target':{'section':'s','label':'x'},'image_data':['data:image/png;base64,TEST']}
    def source(self):return {'passage_id':'E_'+'a'*24,'url':'https://example.org','text':'An original\nsource statement.',
                            'hash':'irrelevant bookkeeping','assessment':{'reason':'already filtered'}}
    def test_compacts_source_metadata_without_altering_original_text(self):
        p=self.source();value=revision_context(self.question(),{'answer':'Draft'},[p])
        self.assertEqual(value['source_passages'][0]['text'],p['text'])
        self.assertNotIn('assessment',value['source_passages'][0]);self.assertNotIn('hash',value['source_passages'][0])
        self.assertEqual(list(value)[-1],'previous_answer')
    def test_rejects_duplicate_or_missing_actual_source_ids(self):
        for passages in [[self.source(),self.source()],[{'text':'No id'}]]:
            with self.assertRaises(ValueError):revision_context(self.question(),'Draft',passages)
    def test_unknown_canonical_ids_cannot_be_promoted(self):
        with self.assertRaises(ValueError):check_note_ids('Reference E_'+'b'*24,['E_'+'a'*24])
    def test_both_conditions_follow_the_same_pipeline_and_target_scope(self):
        class Fake:
            def __init__(self):self.calls=[]
            def call(self,label,prompt,data,schema,**kw):
                self.calls.append((label,prompt,data,kw));return {'answer':'Public coverage notes'}
            def answer(self,label,prompt,data,images):
                self.calls.append((label,prompt,data,images));return 'Target answer'
        outputs=[]
        for passages in [[],[self.source()]]:
            model=Fake();value=revise_with_sources(model,self.question(),'Draft',passages)
            self.assertEqual([c[0] for c in model.calls],['answer_revision'])
            self.assertEqual(model.calls[0][3],self.question()['image_data'])
            self.assertEqual(list(model.calls[0][2])[-1],'previous_answer')
            self.assertEqual(value['reading_model_requests'],0)
            self.assertEqual(value['notes_kind'],'local_source_index_not_semantic_review')
            if passages:self.assertEqual(model.calls[0][2]['source_passages'][0]['text'],passages[0]['text'])
            self.assertNotIn('public_evidence_use_notes',model.calls[0][2])
            self.assertEqual(value['answer'],'Target answer');outputs.append(model.calls)
        self.assertEqual(outputs[0][0][1],outputs[1][0][1])
    def test_long_saved_candidate_uses_a_bounded_view_without_changing_original(self):
        original='Original conclusion.\n'+'Long public explanation. '*5000
        payload=revision_context(self.question(),original,[self.source()])
        self.assertLessEqual(len(payload['previous_answer']),24000)
        self.assertFalse(payload['previous_answer_view_audit']['lossless'])
        self.assertEqual(payload['source_passages'][0]['text'],self.source()['text'])
        self.assertGreater(len(original),24000)

    def test_prompts_do_not_contain_subject_specific_solutions(self):
        for word in ['AGC','CTLE','gain control','reference voltage','data rate']:
            self.assertNotIn(word,READING_PROMPT);self.assertNotIn(word,REVISION_PROMPT)

    def test_failed_reading_preserves_saved_candidate_and_records_fault(self):
        from code_harness.graph_light_filter import LightEvidenceWorkflow
        state={'question':self.question(),'candidate_answer':{'answer':'Saved answer'},'evidence':[]}
        workflow=object.__new__(LightEvidenceWorkflow)
        with tempfile.TemporaryDirectory() as directory:
            workflow.output=Path(directory);workflow.model=object()
            workflow.fault=lambda current,where,error:{'faults':[{'where':where,'message':str(error)}]}
            workflow.record=lambda label,current,update:update
            with patch('code_harness.grounded_revision.revise_with_sources',side_effect=TimeoutError('deadline')):
                update=workflow.revise(state)
            self.assertTrue(update['revision_attempted'])
            self.assertEqual(update['faults'][0]['where'],'grounded_revision')
            self.assertNotIn('candidate_answer',update)
            self.assertEqual(state['candidate_answer']['answer'],'Saved answer')


if __name__=='__main__':unittest.main()
