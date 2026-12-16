import unittest
import tempfile
from pathlib import Path
from code_harness.web import initial_search_query,_focused_context
from code_harness.query_text import query_from_packet
from code_harness.data import packets,save,readable_content


def packet(context, question='Answer printed response unit 1.a. Return ONLY its selected value.'):
    return {'exam_id':'EXAM_PHYSICS_HS2024','shared_context':'','tasks':[{'id':'1.a','context':context,'question':question,'images':[]}]}


class QueryTextTests(unittest.TestCase):
    def test_chinese_english_versions_choose_existing_english(self):
        q=initial_search_query(packet('计算这个有向图的路径数量。\nHow many paths are in this directed graph?'))
        self.assertNotIn('计算',q);self.assertIn('How many paths',q)

    def test_code_literals_and_subtraction_are_not_admin_text(self):
        q=initial_search_query(packet('Geben Sie die Laufzeit an.\nProvide the running time.\nprint("Exam 1.2.2024 (1.a)");\nvalue = n-\n1;'))
        self.assertIn('print("Exam 1.2.2024 (1.a)");',q)
        self.assertIn('value = n- 1;',q)

    def test_exam_word_inside_real_question_is_not_a_header(self):
        q=initial_search_query(packet('How many exam scores exceed the mean?'))
        self.assertIn('exam scores',q)

    def test_wrapped_answer_style_removed_without_changing_code_literal(self):
        q=initial_search_query(packet('Provide the running time.\nYou do not have to justify your\nanswer.\nprint("You do not have to justify your answer.");'))
        self.assertIn('print("You do not have to justify your answer.");',q)
        self.assertEqual(q.count('justify'),1)
    def test_bilingual_query_excludes_admin_and_interface_instructions(self):
        p=packet('ORIGINAL QUESTION PDF PHYSICAL PAGE 2\nInformatik II 2/13 Prüfung 1.2.2024\n(1.a)/2P Betrachten Sie den Graphen.\nConsider the following directed graph.\nWelche Knoten sind erreichbar?\nWhich vertices can be reached?')
        q=initial_search_query(p)
        self.assertIn('directed graph',q);self.assertIn('Which vertices',q)
        for bad in ['PHYSICS','Informatik','2024','Betrachten','Welche','response unit','Return ONLY','1.a']:
            self.assertNotIn(bad,q)

    def test_inline_translation_preserves_formula_and_division(self):
        q=initial_search_query(packet('Es seien Funktionen gegeben. /Given integer-valued functions f and g.\nf(n) / g(n) = n / log(n).'))
        self.assertNotIn('Es seien',q)
        self.assertIn('f(n) / g(n) = n / log(n)',q)

    def test_code_and_all_three_programs_are_retained(self):
        code='unsigned f(unsigned n){\nif (n<2) return 1;\nelse return 2*f(n-1);\n}\nunsigned g(unsigned n){return f(n-1)+f(n-1);}'
        q=initial_search_query(packet('Geben Sie die Laufzeit an.\nProvide the worst-case running time.\n'+code))
        self.assertIn('2*f(n-1)',q);self.assertIn('f(n-1)+f(n-1)',q)
        self.assertNotIn('Geben',q)

    def test_math_indices_and_frequency_row_not_deleted(self):
        p=packet('Häufigkeit /occurencies 1 2 5 7\nA text of characters is given.\nΣ\ni=1\ni\n')
        q=initial_search_query(p)
        self.assertIn('1 2 5 7',q);self.assertIn('i=1 i',q)

    def test_no_translation_is_invented_for_german_only_question(self):
        q=initial_search_query(packet('Geben Sie die Laufzeit an.\nunsigned f(unsigned n){return n;}'))
        self.assertIn('Geben Sie',q)

    def test_explicit_english_source_does_not_change_solver_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'q.json'
            save(p,{'exam_id':'EXAM_2024','tasks':[{'id':'1.a','question':'Original bilingual source','search_text_en':'What is the worst-case running time?'}]})
            batch=packets(p)[0];q=initial_search_query(batch)
            self.assertEqual(q,'What is the worst-case running time?')
            self.assertIn('Original bilingual source',readable_content(batch))
            self.assertNotIn('What is the worst-case',readable_content(batch))

    def test_query_builder_does_not_read_private_fields(self):
        p=packet('What is the running time?');p['rubric']='PRIVATE';p['tasks'][0]['reference_text']='PRIVATE'
        self.assertNotIn('PRIVATE',initial_search_query(p))


if __name__=='__main__':unittest.main()
