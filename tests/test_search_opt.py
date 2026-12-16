import json
import unittest
from unittest.mock import Mock
from code_harness.search_opt import clean_page, relevant_passages, plan_query,normalize_query_plan
from code_harness.web import TavilyWeb
from code_harness.cli import run
from code_harness.data import packets,save,digest,load
from test_harness import CONFIG,Scripted,DemoExecutor
from pathlib import Path
import tempfile,copy


class SearchOptimizationTests(unittest.TestCase):
    def test_compact_keeps_legacy_query_result_order_and_all_sources(self):
        client=Mock()
        client.search.return_value={'results':[{'url':f'https://example.org/{i}','title':f'Source {i}',
            'raw_content':'* [Navigation menu](https://example.org/menu)\n'+('An actual explanatory paragraph about algorithms. '*100)} for i in range(5)]}
        web=TavilyWeb({'enabled':True,'content_processing':'compact','max_result_chars':1200,'max_output_chars':8000},client)
        query='original full question including options and program code'
        result=web.execute('web_search',{'query':query})
        self.assertEqual(client.search.call_args.kwargs['query'],query)
        self.assertEqual([x['url'] for x in result['results']],[f'https://example.org/{i}' for i in range(5)])
        self.assertTrue(all(len(x['content'])<=1200 for x in result['results']))
        self.assertTrue(all('Navigation menu' not in x['content'] for x in result['results']))
        self.assertTrue(result['truncated']);self.assertLessEqual(len(json.dumps(result,ensure_ascii=False)),8000)

    def test_compact_does_not_keyword_filter_results(self):
        client=Mock();client.search.return_value={'results':[{'url':'https://example.org/a','title':'Result','content':'An unrelated sentence remains available for the model to evaluate.'}]}
        result=TavilyWeb({'enabled':True,'content_processing':'compact'},client).execute('web_search',{'query':'mutex threads'})
        self.assertEqual(len(result['results']),1)
        self.assertIn('unrelated sentence',result['results'][0]['content'])

    def test_slightly_long_query_is_bounded_without_new_model_generation(self):
        original=' '.join('term'+str(i) for i in range(31))
        plan=normalize_query_plan({'query':original,'keywords':['term']})
        self.assertEqual(len(plan['query'].split()),30)
        self.assertEqual(plan['original_query'],original);self.assertTrue(plan['query_shortened'])
    def test_navigation_removed_but_code_and_equations_preserved(self):
        original='* [C++ Interview Questions and Answers](https://example.org/menu)\nPrivacy policy\nMutex ownership constrains threads.\nprint("a");\nT(n) = 2*T(n/2) + n\nMutex ownership constrains threads.'
        text,audit=clean_page(original)
        self.assertNotIn('Interview',text);self.assertNotIn('Privacy',text)
        self.assertIn('print("a");',text);self.assertIn('T(n) = 2*T(n/2) + n',text)
        self.assertEqual(text.count('Mutex ownership'),1);self.assertEqual(audit['removed_lines'],3)

    def test_relevance_keeps_late_useful_passage_without_rewriting(self):
        original='\n'.join('Unrelated recipe paragraph '+str(i) for i in range(100))+'\nA mutex only synchronizes threads acquiring the same lock.\nprint("c");'
        excerpt,meta=relevant_passages(original,'C++ mutex thread lock ordering',700)
        self.assertIn('A mutex only synchronizes threads acquiring the same lock.',excerpt)
        self.assertIn('print("c");',excerpt);self.assertLessEqual(len(excerpt),700)
        self.assertTrue(meta['excerpted']);self.assertIn('mutex',meta['matched_terms'])

    def test_unrelated_result_is_not_delivered_as_evidence(self):
        client=Mock();client.search.return_value={'results':[{'url':'https://example.org/a','title':'Cooking','raw_content':'A recipe for soup.','content':'Soup ingredients.'}]}
        web=TavilyWeb({'enabled':True,'content_processing':'relevant'},client)
        result=web.execute('web_search',{'query':'mutex threads'})
        self.assertEqual(result['results'],[])
        self.assertEqual(web.last_raw_response,client.search.return_value)

    def test_query_planner_only_receives_question_fields(self):
        provider=Mock();provider.config={'model':'planner'}
        provider.completion_request.return_value={'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'query':'C++ mutex thread interleaving output order','keywords':['mutex','interleaving']})}}],'usage':{}}
        packet={'tasks':[{'id':'1.j','context':'(1.j) C++ thread program','question':'Count outputs','reference_answer':'PRIVATE'}],'rubric':'PRIVATE'}
        result=plan_query(packet,provider,1000)
        request=provider.completion_request.call_args.args[0]
        self.assertNotIn('PRIVATE',json.dumps(request))
        self.assertEqual(request['max_tokens'],512)
        self.assertIn('mutex',result['query'])

    def test_plans_are_applied_without_changing_question_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);save(r/'q.json',{'tasks':[{'id':'q','question':'Compute 2+3.'}]})
            save(r/'plans.json',{'input_sha256':digest(packets(r/'q.json')),'plans':{'q':{'query':'addition arithmetic'}}})
            cfg=copy.deepcopy(CONFIG);cfg['web']={'enabled':True,'max_calls':1,'content_processing':'relevant'}
            web=Mock();web.execute.return_value={'status':'completed','results':[]}
            p=Scripted(['{"action":"final","answers":{"q":"5"}}'])
            run(cfg,r/'q.json',r/'run',p,DemoExecutor(),demo=True,web=web,search_plans=r/'plans.json')
            self.assertEqual(web.execute.call_args.args[:2],('web_search',{'query':'addition arithmetic'}))
            self.assertEqual(load(r/'run/manifest.json')['strategy_id'],'code-search-v3')
            self.assertIn('Compute 2+3.',str(p.seen[0][1]))
            self.assertNotIn('addition arithmetic',str(p.seen[0][1]))

    def test_read_cleans_without_requiring_a_query(self):
        client=Mock();client.extract.return_value={'results':[{'url':'https://example.org/a','raw_content':'Privacy policy\nA substantive paragraph about algorithms.'}]}
        web=TavilyWeb({'enabled':True,'content_processing':'relevant'},client)
        result=web.execute('web_read',{'url':'https://example.org/a'})
        self.assertEqual(result['results'][0]['content'],'A substantive paragraph about algorithms.')


if __name__=='__main__':unittest.main()
