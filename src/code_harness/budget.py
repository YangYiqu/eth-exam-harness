"""Offline, deliberately conservative request sizing. No tokenizer/server calls."""
import json

DEFAULT_NODE_OUTPUT_TOKENS = {
    'answer':32768,'final':65536,'planning':2048,'claims':4096,
    'filter':8192,'code':8192,'audit':2048,'grading':8192,'structured':4096,
}

def positive_int(value,name):
    if type(value) is not int or value<1:raise ValueError(name+' must be a positive integer')
    return value

def node_kind(label='',text_output=False,source_output=False):
    name=label.lower()
    if source_output or name.startswith(('code_source','probe_code')):return 'code'
    if name.startswith(('answer_revision','revise','final')):return 'final'
    if text_output:return 'answer'
    if name.startswith(('evidence_filter','review')):return 'filter'
    if name.startswith(('claim_ledger','initialize')):return 'claims'
    if name.startswith(('decide','gap_decide','plan','probe_action','probe_fallback')):return 'planning'
    if name.startswith(('audit','stopping_review','consistency','check')):return 'audit'
    if name.startswith(('grad','score')):return 'grading'
    return 'structured'

def estimate_input_tokens(request,config):
    images=0
    def scrub(value):
        nonlocal images
        if isinstance(value,dict):
            if value.get('type') in ('image_url','input_image'):
                images+=1;return {'type':'image_placeholder'}
            return {k:scrub(v) for k,v in value.items() if not k.startswith('_harness_')}
        if isinstance(value,list):return [scrub(v) for v in value]
        return value
    content={k:v for k,v in request.items() if k not in ('max_tokens','stream','stream_options','model')}
    # One UTF-8 byte per estimated text token intentionally over-reserves ordinary
    # English/CJK byte-BPE text. Model chat templates/vision encoders remain unknown.
    byte_count=len(json.dumps(scrub(content),ensure_ascii=False,separators=(',',':')).encode('utf-8'))
    reserve=positive_int(config.get('image_token_reserve',16384),'image_token_reserve')
    overhead=positive_int(config.get('chat_template_token_reserve',256),'chat_template_token_reserve')
    return {'estimated_prompt_tokens':byte_count+images*reserve+overhead,
            'text_utf8_bytes':byte_count,'image_count':images,'image_token_reserve_each':reserve,
            'chat_template_token_reserve':overhead,'estimator':'utf8_bytes_plus_image_reserve',
            'exact':False}

def output_budget(request,config):
    kind=request.get('_harness_node_kind','answer')
    label=request.get('_harness_node_label','')
    overrides=config.get('node_output_tokens',{})
    if not isinstance(overrides,dict):raise ValueError('node_output_tokens must be an object')
    limit=positive_int(overrides.get(label,overrides.get(kind,DEFAULT_NODE_OUTPUT_TOKENS.get(kind,4096))),'node output limit')
    requested=request.get('max_tokens',config.get('max_tokens',4096))
    if requested!='auto':limit=min(limit,positive_int(requested,'max_tokens'))
    base_limit=limit
    multiplier=positive_int(config.get('output_token_multiplier',1),'output_token_multiplier')
    limit*=multiplier
    window=config.get('context_window')
    metadata={'policy':'local_estimate','node_kind':kind,'node_label':label,'base_node_output_limit':base_limit,
              'output_token_multiplier':multiplier,'node_output_limit':limit,'online_probe_requests':0}
    if window is None:
        if requested=='auto':raise ValueError('auto output budget requires a configured context_window')
        return limit,dict(metadata,max_tokens=limit,context_check='not_available_without_context_window')
    if type(window) is not int or window<1024:raise ValueError('context_window must be an integer >= 1024')
    estimate=estimate_input_tokens(request,config)
    safety=positive_int(config.get('context_safety_tokens',min(2048,max(64,window//16))),'context_safety_tokens')
    remaining=window-estimate['estimated_prompt_tokens']-safety
    if remaining<1:raise ValueError('No output space under local context estimate; reduce input/images or configure verified model-specific reserves')
    return min(limit,remaining),dict(metadata,**estimate,context_window=window,safety_tokens=safety,
        max_tokens=min(limit,remaining),remaining_estimated_output_tokens=remaining)
