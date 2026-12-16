"""Exam-independent protocol and executable-code readiness gate."""
import argparse
import json
from pathlib import Path
from .graph_feedback import StructuredModel, object_schema, string, array, save, validate_verification_code, CODE_SOURCE_PROMPT, CODE_MINIMAL_PROMPT
from .graph_integrity import digest
from .runtime_contract import KINDS,runtime_input,validate_program_interface,computed_fields


def provider_identity(config):
    return digest({k:v for k,v in config.items() if k!='api_key_env'})


def require_gate(path,provider,profile=None):
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('status') not in ['passed','passed_with_repairs'] or value.get('provider_identity')!=provider_identity(provider):
        raise ValueError('Protocol/code preflight not passed for this exact provider configuration')
    if profile is not None and value.get('profile')!=profile:raise ValueError('Readiness profile differs; run the current preflight')
    return value


def run_gate(config,output,executor):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'GATE_RESULT.json').exists():raise ValueError('Readiness directory already has results; use a fresh directory for a fresh check')
    model=StructuredModel(config['provider'],output);cases=[]
    available=model.provider.models();save(output/'available_models.json',available)
    if config['provider']['model'] not in available:raise ValueError('Configured deployment unavailable')
    result={'status':'running','profile':'adaptive_runtime_v3','provider_identity':provider_identity(config['provider']),'exam_material_read':False,'cases':cases}
    save(output/'GATE_RESULT.json',result)
    try:
        value=model.answer('probe_plain','Give a short ordinary-text readiness response starting with ready. A brief public justification is allowed.',{})
        if value.split()[0].rstrip('.,!').casefold()!='ready':raise ValueError('Plain-answer protocol mismatch')
        cases.append({'case':'plain_answer','passed':True,'output':value})
        from .graph_feedback import choices
        schema=object_schema({'target_id':choices(['probe']),'action':choices(['finish']),'query':string(100),'url_id':choices(['']),
            'working_conclusion':string(900),'missing_information':string(350),'expected_information':string(350),'reason':string(500),'evidence_ids':array(string(100),5),'evidence_effect':choices(['none'])})
        from .graph_adaptive import DECIDE_PROMPT,GROUND_PROMPT,CODE_PROMPT,validate_grounded
        value=model.call('probe_action',DECIDE_PROMPT,{'question':{'id':'probe','text':'A readiness probe is complete. No tools or unresolved issues remain.'},'instruction':'Choose finish with empty query, url_id, expected_information and evidence_ids. State readiness as the working conclusion.'},schema)
        if value['action']!='finish' or value['query'] or value['url_id'] or value['expected_information'] or not value['reason']:raise ValueError('Decision protocol values mismatch')
        cases.append({'case':'compact_action','passed':True,'output':value})
        small=object_schema({k:schema['properties'][k] for k in ['action','query','url_id','reason','working_conclusion']})
        value=model.call('probe_fallback_action','Return only action,query,url_id,reason,working_conclusion as actual values. Choose finish because readiness is complete, empty query/url_id, and a short public reason/conclusion.',{},small)
        if value['action']!='finish' or value['query'] or value['url_id']:raise ValueError('Fallback action mismatch')
        cases.append({'case':'compact_fallback_action','passed':True,'output':value})
        question={'id':'probe','text':'An indexed hash table has size 4, two inserted keys 0 and 9, value 0 at index 1 and value 9 at index 3.'}
        schema=object_schema({'kind':choices(KINDS),'status':choices(['verified','uncertain']),'data':{'type':'object','additionalProperties':True},'check_note':string(700)})
        ground=model.call('probe_ground',GROUND_PROMPT,{'question':question,'verification_goal':'Represent the original occupied positions, without solving anything.'},schema,lambda v:validate_grounded(v,question))
        data=validate_grounded(ground,question)
        if ground['status']!='verified' or {e['index']:e['value'] for e in data['entries']}!={1:0,3:9}:raise ValueError('Input grounding probe mismatch')
        cases.append({'case':'grounded_input','passed':True,'output':ground})
        for n,values in enumerate([[2,5,9],[-3,0,7]],1):
            schema=object_schema({'language':string(20),'code':string(4000)})
            stdin=runtime_input({'kind':'calculation','numbers':values,'requested_scope':'given_inputs'},
                                getattr(executor,'python_packages',()))
            data={'goal':'Write a complete Python program computing the sum of squares of numbers from stdin JSON and print JSON with computed observations.sum_squares and structured coverage. Use json.dumps.',**stdin}
            source_mode=config['provider'].get('code_response_mode')=='fenced_source'
            def check(v):
                validate_verification_code(dict(v,stdin=stdin['stdin_json']));validate_program_interface(v,stdin)
            code=model.call(f'probe_code_{n}',CODE_PROMPT,data,schema,check,source_output=source_mode)
            check(code)
            outcome=executor.execute(dict(code,stdin=stdin['stdin_json']))
            save(output/f'code_{n}_execution.json',{'request':code,'result':outcome})
            observation=json.loads(outcome['stdout'])
            if outcome.get('exit_code')!=0 or not isinstance(observation,dict) or computed_fields(observation).get('sum_squares')!=sum(x*x for x in values):raise ValueError('Code execution probe mismatch')
            alternate=[v+1 for v in values]
            alternate_stdin=runtime_input({'kind':'calculation','numbers':alternate,'requested_scope':'given_inputs'})
            replay=executor.execute(dict(code,stdin=alternate_stdin['stdin_json']))
            save(output/f'code_{n}_alternate_execution.json',{'request':dict(code,stdin=alternate_stdin['stdin_json']),'result':replay})
            if replay.get('exit_code')!=0 or computed_fields(json.loads(replay['stdout'])).get('sum_squares')!=sum(x*x for x in alternate):
                raise ValueError('Same generated code failed changed stdin; precomputed answers cannot pass readiness')
            cases.append({'case':f'code_{n}','passed':True,'result':outcome})
        # Exercise the actual extraction -> generation -> audits -> runtime chain.
        from .graph_adaptive import AdaptiveWorkflow
        chain_cases=[('array','Given array values [4, -1, 8]. Compute the sum of these given values.',11),
                     ('mapping','Given the character frequency mapping x -> 2, y -> 5, z -> 1. Compute the total frequency.',8)]
        for name,text,expected in chain_cases:
            out=output/('chain_'+name);chain_model=StructuredModel(config['provider'],out)
            flow=AdaptiveWorkflow(chain_model,None,executor,out,{'web':0,'code':2,'steps':3})
            state={'question':{'id':'probe_'+name,'text':text,'image_data':[]}}
            state.update(flow.bootstrap(state));state.update(flow.keep(state,'Preflight candidate; no exam answer.','initial'))
            state['action']={'query':text+' Print the computed number as observations.value, using Python. Coverage scope is given_inputs.',
                             'purpose':'Exercise runtime contract','target_gap_id':''}
            state.update(flow.code(state))
            tool=state.get('latest_tool',{});item=state['tool_evidence'].get(tool.get('evidence_id'),{})
            observation=item.get('observations') or {}
            if (not item.get('adequate_for_goal') or computed_fields(observation).get('value')!=expected):
                raise ValueError('End-to-end '+name+' runtime contract/coverage probe failed; inspect chain events')
            if item['runtime_input']['stdin_json']!=json.loads((out/'tools'/tool['evidence_id']/'intent.json').read_text())['stdin']:
                raise ValueError('Actual chain stdin differs from generation/audit contract')
            cases.append({'case':'chain_'+name,'passed':True,'code_executions':state['code_count'],'observation':observation})
        errors=list(output.glob('**/model_calls/*/validation_error.json'))
        recovered=[p for p in output.glob('**/model_calls/*/raw.json') if json.loads(p.read_text(encoding='utf-8')).get('_format_recovery')]
        if recovered:raise ValueError('Readiness cannot rely on client completion of incomplete output')
        result.update(status='passed_with_repairs' if errors else 'passed',first_attempt_success=not errors,validation_repairs=len(errors))
    except Exception as exc:
        result.update(status='failed',error_type=type(exc).__name__,message=str(exc)[:1200])
    result['model_requests']=len(list(output.glob('**/model_calls/*/intent.json')))
    result['budget_probes']=len(list(output.glob('**/model_calls/*/budget_probe.json')))
    result['actual_code_executions']=len(list(output.glob('code_*_execution.json')))+len(list(output.glob('chain_*/tools/code_*/response.json')))
    save(output/'GATE_RESULT.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text(encoding='utf-8'))
    from .executor import DockerExecutor
    result=run_gate(config,args.output,DockerExecutor(config.get('executor',{})))
    print(json.dumps(result,ensure_ascii=False))
    if result['status'] not in ['passed','passed_with_repairs']:raise SystemExit(1)


if __name__=='__main__':main()
