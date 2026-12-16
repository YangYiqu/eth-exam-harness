import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from code_harness.knowledge import validate_assessments,candidate_passages,knowledge_text,topic_plan,validate_settings,source_units,model_json
from code_harness.agent import solve
from code_harness.cli import run
from code_harness.data import packets,save,digest,load
from test_harness import CONFIG,PACKET,Scripted


class KnowledgeTests(unittest.TestCase):
    def test_planner_does_not_insert_an_unprovided_recurrence_equation(self):
        first={'needs':{'1.a':{'knowledge_needed':'How to solve T(n) = 2T(n-1)?','query':'T(n) = 2T(n-1) analysis'}}}
        second={'needs':{'1.a':{'knowledge_needed':'How to derive runtime recurrences from recursive call counts?','query':'derive recursive runtime recurrence actual call counts'}}}
        provider=Mock();provider.config={'model':'planner'}
        def response(obj):return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(obj)}}]}
        provider.completion_request.side_effect=[response(first),response(second)]
        plan,_=topic_plan(PACKET,provider,validate_settings({}))
        self.assertEqual(plan['planner_calls'],2)
        self.assertNotIn('T(n) =',plan['topics'][0]['query'])

    def test_passage_ids_extract_source_text_instead_of_model_quotations(self):
        source='The source text explains the recursive call tree.'
        sources={'S1':{'topic_id':'K1','passages':[{'passage_id':'P1','text':source}]}}
        rows={'assessments':[{'topic_id':'K1','source_id':'S1','rating':'direct','reason':'method',
                              'passage_ids':['P1','unknown'],'quotes':['A made-up quotation.']}]}
        checked,rejected=validate_assessments(rows,[{'topic_id':'K1'}],sources)
        self.assertEqual(checked[0]['quotes'],[source]);self.assertEqual(rejected[0]['reason'],'unknown_passage_id')

    def test_incomplete_model_response_is_saved_before_rejection(self):
        provider=Mock();provider.config={'model':'reviewer'}
        raw={'choices':[{'finish_reason':'length','message':{'content':'{"partial":'}}]}
        provider.completion_request.return_value=raw
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'raw.json'
            with self.assertRaises(ValueError):model_json(provider,'prompt',{}, {},1000,60,p)
            self.assertEqual(load(p),raw)

    def test_knowledge_provider_rejects_embedded_credentials(self):
        from code_harness.cli import validate_config
        cfg=copy.deepcopy(CONFIG);cfg['knowledge_provider']=dict(CONFIG['provider'],api_key='PRIVATE')
        with self.assertRaises(ValueError):validate_config(cfg)

    def test_each_program_is_paired_with_its_own_unit(self):
        context='(2.b.1)\nfor (int i=0;i<n;i++) work();\n(2.b.2)\nreturn 2*f(n-1);\n(2.b.3)\nreturn f(n-1)+f(n-1);'
        packet={'tasks':[{'id':'2.b.1','context':context,'question':'Answer unit1'},
                         {'id':'2.b.2','context':'Use the complete original page context','question':'Answer unit2'},
                         {'id':'2.b.3','context':'Use the complete original page context','question':'Answer unit3'}]}
        units=source_units(packet)
        self.assertIn('for (int',units[0]['question_fragment_english'])
        self.assertNotIn('for (int',units[1]['question_fragment_english'])
        self.assertIn('2*f(n-1)',units[1]['question_fragment_english'])
        self.assertIn('f(n-1)+f(n-1)',units[2]['question_fragment_english'])

    def test_planner_repairs_missing_coverage_without_searching_partial_plan(self):
        packet=copy.deepcopy(PACKET);packet['tasks'].append({'id':'1.b','question':'What is 3+4?','context':'','images':[]})
        first={'needs':{'1.a':{'knowledge_needed':'How is integer addition computed?','query':'integer addition arithmetic'}}}
        second=copy.deepcopy(first);second['needs']['1.b']=copy.deepcopy(first['needs']['1.a'])
        provider=Mock();provider.config={'model':'planner'}
        def response(obj):return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(obj)}}]}
        provider.completion_request.side_effect=[response(first),response(second)]
        plan,raw=topic_plan(packet,provider,validate_settings({}))
        self.assertEqual(plan['planner_calls'],2);self.assertEqual(len(raw['attempts']),2)
        self.assertEqual(plan['topics'][0]['task_ids'],['1.a','1.b'])

    def test_only_verbatim_quotes_from_shown_passages_are_usable(self):
        quote='Each recursive call decreases n by one.'
        sources={'S1':{'topic_id':'T1','passages':[{'text':quote}]}}
        obj={'assessments':[{'topic_id':'T1','source_id':'S1','rating':'direct','reason':'method','quotes':[quote,'Invented source quotation is not evidence.']}]}
        ok,bad=validate_assessments(obj,[{'topic_id':'T1'}],sources)
        self.assertEqual(ok[0]['quotes'],[quote]);self.assertEqual(len(bad),1)
        self.assertTrue(ok[0]['usable'])

    def test_unknown_source_is_rejected(self):
        ok,bad=validate_assessments({'assessments':[{'topic_id':'T1','source_id':'unknown'}]},[{'topic_id':'T1'}],{})
        self.assertFalse(ok);self.assertEqual(bad[0]['reason'],'invalid_or_duplicate_reference')

    def test_late_relevant_passage_survives_long_pdf_line(self):
        text='Generic introductory content. '*400+'Kruskal selects the cheapest edge that does not create a cycle.'
        selected=candidate_passages(text,'Kruskal cheapest edge cycle',2400)
        self.assertTrue(any('Kruskal selects' in p['text'] for p in selected))

    def test_math_macro_preamble_is_removed(self):
        text='\\( \\newcommand{\\N}{N} \\newcommand{\\R}{R} \\)\nThe running time counts operations.'
        cleaned,audit=knowledge_text(text)
        self.assertNotIn('newcommand',cleaned);self.assertIn('counts operations',cleaned)
        self.assertEqual(audit['removed_macro_lines'],1)

    def test_planner_must_cover_all_requested_ids_and_has_no_rubric(self):
        packet=copy.deepcopy(PACKET);packet['rubric']='PRIVATE';packet['tasks'][0]['reference_text']='PRIVATE'
        provider=Mock();provider.config={'model':'planner'}
        provider.completion_request.return_value={'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'needs':{'other':{'knowledge_needed':'How to count operations?','query':'running time analysis'}}})}}]}
        with self.assertRaises(ValueError):topic_plan(packet,provider,validate_settings({}))
        self.assertNotIn('PRIVATE',json.dumps(provider.completion_request.call_args.args[0]))

    def test_prepared_knowledge_is_not_counted_as_new_search_tool_execution(self):
        cfg=copy.deepcopy(CONFIG);cfg['agent']['max_tool_calls']=0
        cfg['web']={'enabled':True,'search_policy':'knowledge','max_calls':4}
        p=Scripted(['{"action":"final","answers":{"1.a":"5"}}']);events=[]
        evidence={'status':'completed','kind':'question_aligned_knowledge','topics':[],'coverage':[],
                  'preparation_calls':{'planner':1,'reviewer':1,'web_search':2}}
        result=solve(PACKET,p,None,cfg,events.append,prepared_knowledge=evidence)
        self.assertEqual(result['tool_counts'],{'execute_code':0,'web_search':0,'web_read':0})
        self.assertEqual(events[0]['event'],'knowledge_evidence')
        self.assertIn('pre_answer_knowledge',p.seen[0][-1]['content'])
        self.assertNotIn('Search action:',p.seen[0][0]['content'])

    def test_cli_records_preparation_counts_and_never_constructs_runtime_web(self):
        cfg=copy.deepcopy(CONFIG);cfg['agent']['max_tool_calls']=0
        cfg['web']={'enabled':True,'search_policy':'knowledge','max_calls':4}
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);save(r/'q.json',{'tasks':[{'id':'q','question':'What is 2+3?'}]});batch=packets(r/'q.json')[0]
            evidence={'status':'completed','kind':'question_aligned_knowledge','topics':[],'coverage':[],
                      'preparation_calls':{'planner':1,'reviewer':1,'web_search':2}}
            save(r/'pack.json',{'input_sha256':digest([batch]),'batches':{batch['group']:{'question_packet_sha256':digest(batch),'tool_output':evidence}}})
            with patch('code_harness.cli.TavilyWeb',side_effect=AssertionError('No runtime search')):
                run(cfg,r/'q.json',r/'out',provider=Scripted(['{"action":"final","answers":{"q":"5"}}']),knowledge_pack=r/'pack.json')
            manifest=load(r/'out/manifest.json');self.assertEqual(manifest['strategy_id'],'knowledge-only-v1')
            self.assertEqual(manifest['preparation_calls']['web_search'],2)


if __name__=='__main__':unittest.main()
