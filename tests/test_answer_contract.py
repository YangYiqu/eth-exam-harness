import json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from code_harness.answer_contract import EXAM_ANSWER_CONTRACT
from code_harness.graph_feedback import StructuredModel,object_schema,string


class AnswerBoundaryTests(unittest.TestCase):
    def generate(self,label,text,prompt='Node instructions'):
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,{'TEST_ANSWER_KEY':'fixture'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'fixture','api_key_env':'TEST_ANSWER_KEY'},directory)
            model.provider.completion_request=Mock(return_value={'choices':[{'finish_reason':'stop','message':{'content':text}}]})
            result=model.call(label,prompt,{},object_schema({'answer':string(12000)}),text_output=True)
            return result,model.provider.completion_request.call_args.args[0]

    def test_answer_wire_prompt_keeps_subject_proof_without_requesting_a_tool_postscript(self):
        text='42\n\nJustification: substituting x = 6 gives 7x = 42.'
        result,request=self.generate('answer_revision',text)
        self.assertEqual(result['answer'],text)
        self.assertIn(EXAM_ANSWER_CONTRACT,request['messages'][0]['content'])
        self.assertNotIn('Give the committed answer and a concise public justification',request['messages'][0]['content'])

    def test_source_reading_stays_a_separate_public_audit_not_an_exam_solution(self):
        notes='Source S1 concerns a different domain; do not transfer its constants.'
        result,request=self.generate('source_reading',notes,'Return public evidence notes only')
        self.assertEqual(result['answer'],notes)
        self.assertNotIn(EXAM_ANSWER_CONTRACT,request['messages'][0]['content'])

    def test_main_revision_prompts_share_the_answer_boundary(self):
        from code_harness.grounded_revision import REVISION_PROMPT
        from code_harness.graph_adaptive import REVISE_PROMPT
        from code_harness.graph_answer_first import REVISE_PROMPT as small
        from code_harness.graph_evidence import FINAL_PROMPT
        for prompt in [REVISION_PROMPT,REVISE_PROMPT,small,FINAL_PROMPT]:
            self.assertIn(EXAM_ANSWER_CONTRACT,prompt)
            self.assertNotIn('Cite supplied source IDs',prompt)
