import json,re,unittest
from code_harness.context_views import lossless_view,expand_series,bounded_history,context_view
class ContextViewsTests(unittest.TestCase):
 def test_ascii_encoding_is_exactly_reversible(self):
  original='The result is wrong.\n```text\n'+''.join('      |'+' '*(i+1)+'\\\n' for i in range(700))+'```\nFinal result: 17, unchanged.\n'
  compact,audit=lossless_view(original);body=compact.split('\n',1)[1]
  restored=re.sub(r'\[\[EXACT_ASCII_ROW_SERIES (.*?)\]\]\n',lambda m:expand_series(json.loads(m[1])),body)
  self.assertEqual(restored,original);self.assertLess(len(compact),2000);self.assertTrue(audit['lossless'])
 def test_non_diagram_prose_is_not_changed_for_grading(self):
  text=('A substantive scientific explanation.\n'*5000)+'Conclusion.'
  self.assertEqual(lossless_view(text)[0],text)
 def test_dependency_budget_preserves_original_and_marks_excerpt(self):
  raw={'a':{'answer':'start\n'+'important details\n'*2000+'Final answer','complete_response':True}}
  view,audit=bounded_history(raw,1200)
  self.assertLessEqual(len(view['a']['answer']),1200);self.assertTrue(view['a']['context_is_excerpt']);self.assertFalse(audit['a']['lossless']);self.assertGreater(len(raw['a']['answer']),1200)
 def test_combined_history_budget(self):
  views,audit=bounded_history({str(i):{'answer':'x'*8000} for i in range(8)},12000)
  self.assertLessEqual(sum(len(v['answer']) for v in views.values()),12000)
if __name__=='__main__':unittest.main()
