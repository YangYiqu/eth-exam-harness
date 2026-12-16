import io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from code_harness.graph_feedback import StructuredModel
class InitialTransportTests(unittest.TestCase):
 def test_complete_long_repeated_answer_is_retained_verbatim(self):
  answer=('This is a repeated public calculation with a committed result.\n\n'*10)+'Result: 4.'
  class Opener:
   def open(self,request,timeout=None):
    self.payload=json.loads(request.data)
    events=[{'choices':[{'delta':{'content':answer[i:i+7]},'finish_reason':None}]} for i in range(0,len(answer),7)]
    events.append({'choices':[{'delta':{},'finish_reason':'stop'}]})
    return io.BytesIO((''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n').encode())
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'TEST_KEY':'test'}):
   model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_KEY','max_tokens':1000,'max_public_answer_chars':30},tmp);opener=Opener();model.provider.opener=opener
   actual=model.answer('initial_answer_1','Answer the original target',{'question':{'id':'a','input_mode':'text','text':'2+2?'}})
   self.assertEqual(actual,answer);self.assertTrue(opener.payload['stream'])
   warning=json.loads(next(Path(tmp).rglob('answer_quality_warnings.json')).read_text())
   self.assertIn('long_public_answer',warning['warnings']);self.assertIn('repeated_public_paragraphs',warning['warnings'])
 def test_unfinished_stream_is_not_accepted_as_complete(self):
  class Opener:
   def open(self,request,timeout=None):return io.BytesIO(b'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"length"}]}\n\n')
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'TEST_KEY':'test'}):
   model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_KEY','max_tokens':100},tmp);model.provider.opener=Opener()
   with self.assertRaises(ValueError):model.answer('initial_answer_1','Answer',{})
if __name__=='__main__':unittest.main()
