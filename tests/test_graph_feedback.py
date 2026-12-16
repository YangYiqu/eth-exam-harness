import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import io
import os
from unittest.mock import patch

from code_harness.graph_feedback import LegacyFeedbackWorkflow as FeedbackWorkflow, StructuredModel, clean_passages, similar_query, original_excerpt, streaming_string_error, recover_whitespace_object, parse_json_content, object_schema, string, validate_verification_code
from code_harness.graph_integrity import bind_run, has_observation, exit_code_for_outcome
from code_harness.graph_preflight import require_gate, provider_identity


class FakeWeb:
    def __init__(self):self.calls=0
    def execute(self,name,args):
        self.calls+=1
        self.last_raw_response={'results':[{'url':'https://example.org/source','title':'Thread execution','raw_content':'Each thread follows its own program order. Creating a worker does not force a particular interleaving after creation. A shared lock constrains threads that acquire it, rather than every operation in the process.'}]}
        return {'status':'completed'}


class FakeCode:
    def __init__(self):self.calls=0
    def execute(self,args):
        self.calls+=1
        return {'status':'completed','exit_code':0,'stdout':'{"value": 9}','stderr':'','truncated':False}


class FakeModel:
    def __init__(self):self.payloads=[];self.plan=0
    def call(self,label,prompt,data,schema,validator=None,images=(),**kwargs):
        self.payloads.append((label,data))
        if label=='initialize':result={'facts':[{'quote':'original condition','condition':'Keep original ordering'}],'knowledge_needs':['What ordering applies?']}
        elif label.startswith('contract_'):
            result={'scope':'given_inputs','method':'calculation','constraints':[{'source_quote':'original condition','meaning':'Use source'}],'domain':'Given inputs','coverage_argument':'Direct calculation'}
        elif label.startswith('audit_'):
            result={'suitability':'sufficient','coverage':'complete','preserves_conditions':True,'findings':[]}
        elif label.startswith('review'):
            selected=[]
            if data['new_passages']:
                p=data['new_passages'][0]
                selected=[{'passage_id':p['passage_id'],'gap_id':'K1','source_match':'general_knowledge','differences':'Different example','supports':'Within-thread ordering'}]
            result={'selected':selected,'gap_updates':[{'id':'K1','status':'partial','missing_or_closure':'Need a check','basis':'question','supporting_ids':[]}]}
        elif label.startswith('consistency'):
            result={'verdict':'consistent','issues':[],'limitations':[]}
        elif label.startswith('code_minimal'):
            result={'language':'python','code':'print(1)'}
        elif label.startswith('code_prepare'):
            result={'language':'python','code':'print(1)','stdin':'','verification_goal':'Check a result','expected_observation':'An integer'}
        elif label.startswith('plan'):
            self.plan+=1
            action=['web_search','execute_code','finish'][self.plan-1]
            result={'action':action,'target_gap_id':'K1' if action!='finish' else '', 'query':'specific creation ordering guarantee' if action=='web_search' else '', 'url':'','purpose':'Check unresolved ordering','why_new':'Check creation instead of shared locks'}
        else:result={'selected_option':'','answer':'done','brief_justification':'Checked','supporting_evidence_ids':[],'limitations':[]}
        if validator:validator(result)
        return result


class CleanupTests(unittest.TestCase):
    def test_failed_and_unverified_outcomes_are_not_success_exit_codes(self):
        self.assertEqual(exit_code_for_outcome('failed_planning'),2)
        self.assertEqual(exit_code_for_outcome('answer_unverified'),3)
        self.assertEqual(exit_code_for_outcome('answered_model_checked'),0)
    def test_complete_json_fence_is_formatting_not_a_failed_answer(self):
        self.assertEqual(parse_json_content('```json\n{"value": 9}\n```'),{'value':9})
        for invalid in ['explanation {"value":9}','```json\n{"value":9}\n```\nmore','{"value":9']:
            with self.assertRaises(ValueError):parse_json_content(invalid)
    def test_import_comment_and_unused_definition_programs_are_blocked(self):
        for source in ['import itertools # lots of planning text', '# comments only', 'import os\ndef unused():\n    print(1)\n', 'pass']:
            with self.assertRaisesRegex(ValueError,'Only imports'):
                validate_verification_code({'language':'python','code':source,'stdin':''})
        with self.assertRaises(ValueError):validate_verification_code({'language':'python','code':'if False:\n    assert 1 == 2','stdin':''})
        self.assertTrue(validate_verification_code({'language':'python','code':'assert sum([2, 4]) == 6\nprint("checked")','stdin':''})['contains_assertions'])
        self.assertTrue(validate_verification_code({'language':'python','code':'print(sum([2, 4]))','stdin':''})['has_print'])
        self.assertTrue(validate_verification_code({'language':'java','code':'import java.util.*; public class Main { public static void main(String[] a) { System.out.println(6); } }','stdin':''}))
        with self.assertRaises(ValueError):validate_verification_code({'language':'cpp','code':'#include <iostream>\n// no main','stdin':''})
    def test_unfinished_json_string_limit_and_escaped_content(self):
        schema=object_schema({'answer':string(5)})
        self.assertIsNone(streaming_string_error('{"answer":"ok"}',schema))
        self.assertIsNone(streaming_string_error('{"answer":"a\\"b"}',schema))
        self.assertIn('maxLength',streaming_string_error('{"answer":"123456',schema))
        self.assertIsNone(streaming_string_error('{"answer":"\\u0041\\u0042"}',schema))
        arr=object_schema({'notes':{'type':'array','items':string(5),'maxItems':2}})
        self.assertIn('maxLength',streaming_string_error('{"notes":["123456',arr))
        self.assertIn('maxItems',streaming_string_error('{"notes":["a","b","c',arr))
        self.assertIsNone(streaming_string_error('{"notes":["a","b"]}',arr))
        self.assertIn('whitespace stall',streaming_string_error('{"answer":"ok"'+(' '*1025),schema))

    def test_original_code_spacing_without_changing_literals_or_order(self):
        source='void f() {\n  print("a b");\n  join();\n}'
        self.assertEqual(original_excerpt('void f() { print("a b"); join(); }',source),source)
        self.assertIsNone(original_excerpt('void f() { print("ab"); join(); }',source))
        self.assertIsNone(original_excerpt('void f() { join(); print("a b"); }',source))

    def test_login_table_noise_removed_but_later_body_available(self):
        raw={'results':[{'url':'https://example.org','title':'A page','raw_content':'[](https://medium.com/?source=---nav)\nGet app\n| --- | --- |\n'+('x '*600)+'\nA mutex blocks only callers acquiring the same mutex; other operations still execute.'}]}
        passages,audit=clean_passages(raw,1,'mutex callers','mutex',20000)
        text=''.join(p['text'] for p in passages)
        self.assertNotIn('Get app',text);self.assertNotIn('source=---',text)
        self.assertIn('blocks only callers',text)

    def test_near_duplicate_query_is_blocked(self):
        self.assertTrue(similar_query('mutex thread order output', [{'tool':'web_search','query':'thread mutex output order'}]))
        self.assertFalse(similar_query('join guarantees completion before returning',[{'tool':'web_search','query':'mutex thread order output'}]))


@unittest.skipUnless(importlib.util.find_spec('langgraph'),'optional LangGraph extra not installed')
class WorkflowTests(unittest.TestCase):
    def test_action_ids_map_only_unread_urls_and_need_no_narrative(self):
        class IDs(FakeModel):
            config={'planner_response_mode':'action_ids'}
            def call(self,label,prompt,data,schema,validator=None,*args,**kwargs):
                self.data=data
                value={'action':'web_read','target_gap_id':'K1','query':'','url_id':'U1'}
                from jsonschema import validate
                validate(value,schema);validator(value)
                return value
        with tempfile.TemporaryDirectory() as d:
            model=IDs();flow=FeedbackWorkflow(model,FakeWeb(),FakeCode(),d)
            state={'question':{'text':'original condition'},'gaps':[{'id':'K1','question':'Check condition'}],
                'round':1,'web_count':2,'code_count':0,'no_new':0,
                'history':[{'tool':'web_search','query':'source','source_urls':['https://example.org/read','https://example.org/new']},
                    {'tool':'web_read','url':'https://example.org/read'}]}
            result=flow.plan(state)
            self.assertEqual(model.data['readable_urls'],{'U1':'https://example.org/new'})
            self.assertEqual(result['action']['url'],'https://example.org/new')
            self.assertEqual(result['action']['planner_format'],'action_ids')

    def test_stream_itemwise_length_failure_does_not_drop_other_items(self):
        class Opener:
            def open(self,request,timeout=None):
                value={'selected':[{'passage_id':'too_long','supports':'x'*500},{'passage_id':'good','supports':'ok'}]}
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':json.dumps(value)}}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TEST_GRAPH_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_GRAPH_API_KEY','max_tokens':2048},d)
            model.provider.opener=Opener()
            schema=object_schema({'selected':{'type':'array','items':object_schema({'passage_id':string(30),'supports':string(300)}),'maxItems':6}})
            result=model.call('itemwise_long','Return selections',{},schema,itemwise_fields=('selected',))
            self.assertEqual(result['selected'][1]['passage_id'],'good')
            self.assertFalse(list((Path(d)/'model_calls').glob('*/validation_error.json')))

    def test_planner_compact_fallback_is_model_selected_and_validated(self):
        class Compact(FakeModel):
            def call(self,label,prompt,data,schema,validator=None,*args,**kwargs):
                if not label.startswith('plan_compact'):raise ValueError('Narrative length exceeded')
                value={'action':'execute_code','target_gap_id':'K1','query':'Calculate the sum of the supplied integers','url':''}
                validator(value)
                return value
        with tempfile.TemporaryDirectory() as d:
            flow=FeedbackWorkflow(Compact(),FakeWeb(),FakeCode(),d)
            state={'question':{'text':'Calculate the sum'},'gaps':[{'id':'K1','question':'What is the sum?'}],
                'round':1,'web_count':1,'code_count':0,'no_new':0,'history':[]}
            result=flow.plan(state)
            self.assertEqual(result['action']['action'],'execute_code')
            self.assertEqual(result['action']['query'],'Calculate the sum of the supplied integers')
            self.assertEqual(result['action']['planner_format'],'compact_fallback')

    def test_actual_graph_returns_from_uncertainty_to_planning(self):
        class Replanning(FakeModel):
            def call(self,label,prompt,data,schema,*args,**kwargs):
                if label=='consistency_0':
                    self.payloads.append((label,data))
                    return {'verdict':'uncertain','issues':[],'limitations':['Need reassessment']}
                if label.startswith('plan') and data.get('replans'):
                    self.payloads.append((label,data))
                    return {'action':'finish','target_gap_id':'','query':'','url':'','purpose':'No further useful tool check','why_new':''}
                return super().call(label,prompt,data,schema,*args,**kwargs)
        with tempfile.TemporaryDirectory() as d:
            model=Replanning();flow=FeedbackWorkflow(model,FakeWeb(),FakeCode(),d)
            result=flow.build().invoke({'question':{'id':'generic','text':'original condition','initial_query':'original','image_data':[]}}, {'recursion_limit':100})
            events=[json.loads(x) for x in (Path(d)/'events.jsonl').read_text().splitlines()]
            self.assertEqual(result['replans'],1)
            self.assertIn('replan',[e['node'] for e in events])
            self.assertTrue(any(label.startswith('plan') and data.get('replans')==1 for label,data in model.payloads))
            self.assertTrue(any(label=='final_replan_1' for label,_ in model.payloads))
            self.assertEqual(result['consistency']['verdict'],'consistent')

    def test_final_schema_accepts_registered_alias_then_checks_it(self):
        class AliasFinal(FakeModel):
            def call(self,label,prompt,data,schema,*args,**kwargs):
                self.enums=schema['properties']['supporting_evidence_ids']['items']['enum']
                return {'selected_option':'','answer':'result','brief_justification':'supported','supporting_evidence_ids':['R2_S1_P1'],'limitations':[]}
        with tempfile.TemporaryDirectory() as d:
            model=AliasFinal();flow=FeedbackWorkflow(model,FakeWeb(),FakeCode(),d)
            state={'question':{'text':'q'},'evidence':[{'passage_id':'E_abc'}],'evidence_aliases':{'R2_S1_P1':'E_abc'}}
            state.update(flow.finalize(state))
            self.assertIn('R2_S1_P1',model.enums)
            self.assertFalse(flow.check_final(state)['final_reference_errors'])
    def test_source_repair_stays_in_source_protocol(self):
        class Opener:
            def __init__(self):self.calls=[]
            def open(self,request,timeout=None):
                payload=json.loads(request.data);self.calls.append(payload)
                code='import os' if len(self.calls)==1 else 'print(9)'
                text='```python\n'+code+'\n```'
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':text}}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'TEST_GRAPH_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_GRAPH_API_KEY','max_tokens':2048},d)
            opener=Opener();model.provider.opener=opener
            value=model.call('source_retry','Return source',{},object_schema({'language':string(20),'code':string(1000)}),lambda v:validate_verification_code(dict(v,stdin='')),source_output=True)
            self.assertEqual(value['code'],'print(9)')
            self.assertTrue(opener.calls[1]['messages'][-2]['content'].startswith('```python'))
            self.assertIn('fenced source block',opener.calls[1]['messages'][-1]['content'])

    def test_gate_rejects_unpassed_or_different_provider(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'gate.json';provider={'model':'A','response_mode':'prompt_json'}
            path.write_text(json.dumps({'status':'passed','provider_identity':provider_identity(provider)}))
            require_gate(path,provider)
            with self.assertRaises(ValueError):require_gate(path,dict(provider,model='B'))
            path.write_text(json.dumps({'status':'failed','provider_identity':provider_identity(provider)}))
            with self.assertRaises(ValueError):require_gate(path,provider)

    def test_fenced_source_avoids_json_code_escaping(self):
        class Opener:
            def __init__(self):self.calls=[]
            def open(self,request,timeout=None):
                payload=json.loads(request.data);self.calls.append(payload)
                text='```python\nx = 9\nprint(x)\n```'
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':text}}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'TEST_GRAPH_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_GRAPH_API_KEY','max_tokens':2048},d)
            opener=Opener();model.provider.opener=opener
            value=model.call('source','Return source',{},object_schema({'language':string(20),'code':string(1000)}),source_output=True)
            self.assertEqual(value,{'language':'python','code':'x = 9\nprint(x)'})
            self.assertNotIn('response_format',opener.calls[0])
            self.assertIn('ONE fenced code block labelled',opener.calls[0]['messages'][0]['content'])

    def test_slow_fenced_source_keeps_elapsed_timer_numeric(self):
        import itertools
        class Opener:
            def open(self,request,timeout=None):
                pieces=['```python\nx = 9\n','print(x)\n```']
                return io.BytesIO(''.join('data: '+json.dumps({'choices':[{'delta':{'content':p}}]})+'\n\n' for p in pieces).encode())
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'TEST_GRAPH_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_GRAPH_API_KEY','max_tokens':2048,'node_timeout_seconds':900},d)
            model.provider.opener=Opener()
            value=model.call('slow_source','Return source',{},object_schema({'language':string(20),'code':string(1000)}),source_output=True)
            self.assertEqual(value,{'language':'python','code':'x = 9\nprint(x)'})
            timing=json.loads((Path(d)/'model_calls/slow_source_attempt_1/timing.json').read_text())
            self.assertIsInstance(timing['elapsed_seconds'],(int,float))

    def test_resume_binding_detects_changed_text_image_and_code(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'implementation.py';source.write_text('x=1')
            out=Path(d)/'run';q={'text':'original','image_data':['image-a']}
            bind_run(out,{'model':'test'},q,[source])
            bind_run(out,{'model':'test'},q,[source])
            for altered in [dict(q,text='changed'),dict(q,image_data=['image-b'])]:
                with self.assertRaisesRegex(ValueError,'identity changed'):bind_run(out,{'model':'test'},altered,[source])
            source.write_text('x=2')
            with self.assertRaises(ValueError):bind_run(out,{'model':'test'},q,[source])

    def test_planning_failure_halts_without_normal_answer(self):
        class Broken(FakeModel):
            def call(self,label,*args,**kwargs):
                if label.startswith('plan'):raise ValueError('invalid repeated action')
                return super().call(label,*args,**kwargs)
        with tempfile.TemporaryDirectory() as d:
            model=Broken();flow=FeedbackWorkflow(model,FakeWeb(),FakeCode(),d)
            result=flow.build().invoke({'question':{'id':'test','text':'original condition','initial_query':'original','image_data':[]}})
            self.assertIsNone(result['final']);self.assertEqual(result['outcome'],'failed_planning')
            self.assertEqual(result['stop_reason'],'planner_validation_exhausted')
            self.assertFalse(any(label=='final' for label,_ in model.payloads))
            self.assertTrue(all('condition' not in f for f in result['facts']))
            self.assertEqual(result['assumptions'],[])
            self.assertEqual(result['facts'][0]['quote'],'original condition')

    def test_duplicate_passages_preserve_canonical_references(self):
        class Review(FakeModel):
            def call(self,label,prompt,data,*args,**kwargs):
                pid=data['new_passages'][0]['passage_id']
                return {'selected':[{'passage_id':pid,'gap_id':'K1','source_match':'general_knowledge','differences':'','supports':'Method'}],
                    'gap_updates':[{'id':'K1','status':'partial','missing_or_closure':'Need more','basis':'evidence','supporting_ids':[pid]}]}
        with tempfile.TemporaryDirectory() as d:
            flow=FeedbackWorkflow(Review(),FakeWeb(),FakeCode(),d)
            state={'question':{'text':'q'},'gaps':[{'id':'K1','status':'open'}],'evidence':[],'round':1,'no_new':0,'latest_tool':{'kind':'retrieval'},
                'candidates':[{'passage_id':'R1_S1_P1','hash':'abc','text':'A method explanation','url':'https://example.org','title':'Method'}]}
            state.update(flow.review(state));canonical=state['evidence'][0]['passage_id']
            state.update(round=2,candidates=[{'passage_id':'R2_S1_P9','hash':'abc','text':'A method explanation','url':'https://example.org','title':'Method'}])
            state.update(flow.review(state))
            self.assertEqual(len(state['evidence']),1)
            self.assertEqual(state['gaps'][0]['supporting_ids'],[canonical])
            self.assertEqual(state['evidence_aliases']['R2_S1_P9'],canonical)
            self.assertFalse(any(x['kind']=='gap_update_rejected' for x in state['review_feedback']))

    def test_static_assertion_is_not_runtime_observation(self):
        self.assertFalse(has_observation({'status':'completed','exit_code':0,'stdout':''}))
        self.assertFalse(has_observation({'status':'execution_error','exit_code':1,'stdout':'result'}))

    def test_consistency_conflict_reopens_gap_and_revision_is_bounded(self):
        class Critic(FakeModel):
            def call(self,label,*args,**kwargs):
                if label=='consistency_0':return {'verdict':'inconsistent','issues':[{'scope_id':'K1','claim':'Unsupported conclusion','source_quote':'original condition','problem':'Conflicts with source'}],'limitations':[]}
                if label=='answer_revision':return {'selected_option':'1','answer':'revised','brief_justification':'Source conditions restored','supporting_evidence_ids':[],'limitations':[]}
                return super().call(label,*args,**kwargs)
        with tempfile.TemporaryDirectory() as d:
            model=Critic();flow=FeedbackWorkflow(model,FakeWeb(),FakeCode(),d)
            state={'question':{'text':'original condition'},'gaps':[{'id':'K1','status':'resolved'}],'final':{'answer':'old'},'evidence':[],'answer_revisions':0}
            state.update(flow.consistency_check(state))
            self.assertEqual(state['gaps'][0]['status'],'open')
            state.update(flow.revise_final(state))
            self.assertEqual(state['answer_revisions'],1)
            self.assertEqual(state['final']['answer'],'revised')
            state.update(flow.consistency_check(state));state.update(flow.finish(state))
            self.assertEqual(state['outcome'],'answered_with_open_gaps')

    def test_whitespace_recovery_does_not_invent_required_fields(self):
        schema=object_schema({'language':string(20),'code':string(100)})
        value={'language':'python','code':'print(9)'}
        self.assertEqual(recover_whitespace_object(json.dumps(value)[:-1]+' '*1025,schema),value)
        self.assertIsNone(recover_whitespace_object('{"language":"python"'+' '*1025,schema))
        self.assertIsNone(recover_whitespace_object('{"language":"python'+' '*1025,schema))

    def test_recovered_import_only_code_still_rejected_before_acceptance(self):
        class Opener:
            def __init__(self):self.calls=[]
            def open(self,request,timeout=None):
                payload=json.loads(request.data);self.calls.append(payload)
                value={'language':'python','code':'import os' if len(self.calls)==1 else 'print(9)'}
                content=json.dumps(value)[:-1]+' '*1025
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':content}}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'TEST_GRAPH_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_GRAPH_API_KEY','max_tokens':2048},d)
            opener=Opener();model.provider.opener=opener
            schema=object_schema({'language':string(20),'code':string(100)})
            def check(value):validate_verification_code(dict(value,stdin=''))
            value=model.call('code_example','Return runnable source',{},schema,check)
            self.assertEqual(value['code'],'print(9)');self.assertEqual(len(opener.calls),2)
            error=json.loads((Path(d)/'model_calls/code_example_attempt_1/validation_error.json').read_text())
            self.assertIn('Only imports',error['error'])
            raw=json.loads((Path(d)/'model_calls/code_example_attempt_2/raw.json').read_text())
            self.assertFalse(raw['_format_recovery']['values_changed'])
            self.assertEqual(raw['choices'][0]['finish_reason'],'client_schema_limit')

    def test_structured_local_budget_client_completion_and_cached_result(self):
        class Opener:
            def __init__(self):self.calls=[]
            def open(self,request,timeout=None):
                payload=json.loads(request.data);self.calls.append(payload)
                if payload['max_tokens']==1:
                    return io.BytesIO(json.dumps({'choices':[], 'usage':{'prompt_tokens':100,'completion_tokens':1}}).encode())
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':'{"value":"ok"}'},'finish_reason':None}]})+'\n\ndata: [DONE]\n').encode())
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'TEST_GRAPH_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'replaceable-model','api_key_env':'TEST_GRAPH_API_KEY','max_tokens':'auto','context_window':1024},d)
            opener=Opener();model.provider.opener=opener
            schema=object_schema({'value':string(20)})
            self.assertEqual(model.call('sample','Return JSON',{},schema),{'value':'ok'})
            budget=json.loads((Path(d)/'model_calls/sample_attempt_1/output_budget.json').read_text())
            self.assertEqual(opener.calls[-1]['max_tokens'],budget['max_tokens'])
            self.assertEqual(budget['online_probe_requests'],0)
            self.assertEqual(model.call('sample','Return JSON',{},schema),{'value':'ok'})
            self.assertEqual(len(opener.calls),1)
            with self.assertRaisesRegex(ValueError,'inputs changed'):
                model.call('sample','A different prompt',{},schema)
            raw=json.loads((Path(d)/'model_calls/sample_attempt_1/raw.json').read_text())
            self.assertEqual(raw['choices'][0]['finish_reason'],'client_json_complete')

    def test_repair_contains_previous_rejected_object(self):
        class Opener:
            def __init__(self):self.calls=[]
            def open(self,request,timeout=None):
                payload=json.loads(request.data);self.calls.append(payload)
                value='bad' if len(self.calls)==1 else 'ok'
                content=json.dumps({'value':value})
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':content}}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'TEST_GRAPH_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_GRAPH_API_KEY','max_tokens':1024},d)
            opener=Opener();model.provider.opener=opener
            def check(obj):
                if obj['value']!='ok':raise ValueError('Invalid value')
            self.assertEqual(model.call('repair','Return JSON',{},object_schema({'value':string(20)}),check)['value'],'ok')
            messages=opener.calls[1]['messages']
            self.assertEqual([m['role'] for m in messages],['system','user','assistant','user'])
            self.assertEqual(json.loads(messages[-2]['content']),{'value':'bad'})

    def test_itemwise_schema_does_not_drop_other_entries(self):
        class Opener:
            def open(self,request,timeout=None):
                content=json.dumps({'selected':[{'unexpected':True},{'passage_id':'good'}]})
                return io.BytesIO(('data: '+json.dumps({'choices':[{'delta':{'content':content}}]})+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'TEST_GRAPH_API_KEY':'test-only'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'test','api_key_env':'TEST_GRAPH_API_KEY','max_tokens':1024},d)
            model.provider.opener=Opener()
            schema=object_schema({'selected':{'type':'array','items':object_schema({'passage_id':string(20)}),'maxItems':6}})
            result=model.call('partial','Return JSON',{},schema,itemwise_fields=('selected',))
            self.assertEqual(result['selected'][1]['passage_id'],'good')

    def test_feedback_loop_and_resume_without_repeating_tools(self):
        from langgraph.checkpoint.sqlite import SqliteSaver
        with tempfile.TemporaryDirectory() as d:
            model=FakeModel();web=FakeWeb();code=FakeCode()
            flow=FeedbackWorkflow(model,web,code,d)
            with SqliteSaver.from_conn_string(str(Path(d)/'state.sqlite')) as saver:
                graph=flow.build(saver);options={'configurable':{'thread_id':'test'},'recursion_limit':50}
                state=graph.invoke({'question':{'id':'test','text':'original condition','initial_query':'shared lock definition','image_data':[]}},options)
                self.assertEqual(state['web_count'],2);self.assertEqual(state['code_count'],1)
                self.assertEqual(web.calls,2);self.assertEqual(code.calls,1)
                graph.invoke(None,options)
                self.assertEqual(web.calls,2);self.assertEqual(code.calls,1)
                self.assertEqual(state['final']['answer'],'done')
                self.assertNotIn('image_data',model.payloads[-1][1]['question'])
                # Tool state contains metadata, never all unselected web bodies.
                self.assertNotIn('raw_content',json.dumps(state['history']))

    def test_retrieval_journal_prevents_duplicate_execution(self):
        with tempfile.TemporaryDirectory() as d:
            web=FakeWeb();flow=FeedbackWorkflow(FakeModel(),web,FakeCode(),d)
            s={'question':{'text':'q'},'web_count':0,'round':0,'history':[],
               'action':{'action':'web_search','query':'q','purpose':'first','why_new':'first'}}
            flow.retrieve(s);flow.retrieve(s)
            self.assertEqual(web.calls,1)

    def test_nonretained_final_references_require_repair(self):
        with tempfile.TemporaryDirectory() as d:
            flow=FeedbackWorkflow(FakeModel(),FakeWeb(),FakeCode(),d)
            result=flow.check_final({'evidence':[],'final':{'supporting_evidence_ids':['invented']}})
            self.assertTrue(result['final_reference_errors'])

    def test_itemwise_retention_incremental_gaps_and_unknown_ids(self):
        class Wrong(FakeModel):
            def call(self,*args,**kwargs):
                good={'passage_id':'R1_S1_P1','gap_id':'K1','source_match':'general_knowledge','differences':'Different example','supports':'Useful background'}
                return {'selected':[dict(good,passage_id='unknown'),good],
                        'gap_updates':[{'id':'K1','status':'partial','missing_or_closure':'More needed','basis':'evidence','supporting_ids':['R1_S1_P1']}]}
        with tempfile.TemporaryDirectory() as d:
            flow=FeedbackWorkflow(Wrong(),FakeWeb(),FakeCode(),d)
            state={'question':{'text':'q'},'facts':[],'gaps':[{'id':'K1','status':'open'},{'id':'K2','status':'open'}],'evidence':[],'history':[],
                   'latest_tool':{'kind':'retrieval'},'round':1,'no_new':0,
                   'candidates':[{'passage_id':'R1_S1_P1','text':'real source words are present','hash':'h'}]}
            result=flow.review(state)
            self.assertEqual(len(result['evidence']),1)
            self.assertEqual(result['evidence'][0]['text'],'real source words are present')
            self.assertEqual(result['gaps'][0]['status'],'partial')
            self.assertEqual(result['gaps'][1],state['gaps'][1])
            self.assertEqual(result['no_new'],0)
            self.assertEqual(result['review_feedback'][0]['id'],'unknown')

    def test_registered_tool_ids_and_empty_output_closure(self):
        class ToolReview(FakeModel):
            def call(self,*args,**kwargs):
                return {'selected':[],'gap_updates':[{'id':'K1','status':'resolved','missing_or_closure':'Check completed','basis':'tool','supporting_ids':['code_01']}]}
        with tempfile.TemporaryDirectory() as d:
            flow=FeedbackWorkflow(ToolReview(),FakeWeb(),FakeCode(),d)
            state={'question':{'text':'q'},'facts':[],'gaps':[{'id':'K1','status':'open'}],'evidence':[],'history':[],
                   'latest_tool':{'kind':'code'},'round':1,'no_new':0,'candidates':[],
                   'tool_evidence':{'code_01':{'has_observation':True,'adequate_for_goal':True,'target_gap_id':'K1'}}}
            result=flow.review(state)
            self.assertEqual(result['gaps'][0]['status'],'resolved')
            self.assertEqual(result['review_feedback'],[])
            state['tool_evidence']['code_01']['has_observation']=False
            result=flow.review(state)
            self.assertEqual(result['gaps'][0]['status'],'open')
            self.assertIn('observable',result['review_feedback'][0]['reason'])
            self.assertFalse(flow.check_final({'evidence':[],'tool_evidence':state['tool_evidence'],'final':{'supporting_evidence_ids':['code_01']}})['final_reference_errors'])
            state['tool_evidence']['code_01'].update(has_observation=True,adequate_for_goal=False)
            result=flow.review(state)
            self.assertEqual(result['gaps'][0]['status'],'open')
            self.assertIn('coverage/condition audit',result['review_feedback'][0]['reason'])

    def test_invalid_code_never_reaches_executor(self):
        with tempfile.TemporaryDirectory() as d:
            code=FakeCode();flow=FeedbackWorkflow(FakeModel(),FakeWeb(),code,d)
            state={'code_count':0,'action':{'language':'python','code':'import os # no test','stdin':''}}
            with self.assertRaises(ValueError):flow.execute(state)
            self.assertEqual(code.calls,0)


if __name__=='__main__':unittest.main()
