"""Separate authoritative solver input from retrieval-only PDF text."""
import base64,copy,json
from pathlib import Path

MODES=('images','text','images_verified_text')
VISION_INSTRUCTION=('Read the original attached images directly. Internal id is bookkeeping and may not be printed verbatim. '
 'Answer the requested target directly; do not output its location, transcribe its question text, or answer neighboring units. '
 'Locate ONLY target.section and target.label; other question units outside that target are context, not additional answers. '
 'Use necessary shared options, definitions and code visible in the images. Read mathematical typography, '
 'table positions, graph directions and statement order from the image. Retrieval queries and web passages '
 'are references, never authoritative transcriptions of this question. If the target or a decisive detail '
 'cannot be located/read, state the uncertainty instead of guessing a different row.')

def input_mode(question,has_images=None):
    present=bool(question.get('image_data') or question.get('images')) if has_images is None else bool(has_images)
    mode=question.get('input_mode') or ('images' if present else 'text')
    if mode not in MODES:raise ValueError('input_mode must be images, text or images_verified_text')
    if mode!='text' and not present:raise ValueError('Visual input mode requires attached original images')
    return mode

def target_locator(identity,target=None):
    if target is not None:
        if not isinstance(target,dict) or set(target)-{'section','label'} or not isinstance(target.get('label'),str) or not target['label'].strip():raise ValueError('target requires label and optional section, without extra fields')
        result={'section':target.get('section',''),'label':target['label']}
        if any(not isinstance(v,str) or len(v)>{'section':120,'label':512}[k] for k,v in result.items()):
            raise ValueError('Target section must be <=120 characters and label <=512 characters')
        return result
    # Naming convention only; no formulas, problem data or answers are inferred.
    parts=identity.split('.')
    return {'section':'.'.join(parts[:-1]),'label':parts[-1]} if len(parts)>=3 and parts[-1].isdigit() else {'section':'','label':identity}

def solver_question(question,has_images=None):
    identity=question.get('id')
    if not isinstance(identity,str) or not identity.strip():raise ValueError('Question needs a nonempty id')
    mode=input_mode(question,has_images)
    result={'id':identity,'input_mode':mode,'target':target_locator(identity,question.get('target'))}
    if mode=='text':
        text=question.get('verified_text',question.get('text',''))
        if not isinstance(text,str) or not text.strip():raise ValueError('Text-only question needs original text')
        result['text']=text
    else:
        result['instruction']=VISION_INSTRUCTION
        if mode=='images_verified_text':
            verified=question.get('verified_text')
            if not isinstance(verified,str) or not verified.strip():raise ValueError('images_verified_text requires explicit verified_text; legacy extracted text is not trusted')
            result['verified_text']=verified
    return result

def question_images(question):return [] if question.get('input_mode')=='text' else question.get('image_data',[])

def retrieval_query(question):
    for key in ['initial_query','retrieval_text','text']:
        value=question.get(key)
        if isinstance(value,str) and value.strip():return value.strip()
    return ''

def without_query_metadata(value):
    """Keep retrieved content, URLs and tool evidence, but not echoed query/OCR fields."""
    if isinstance(value,list):return [without_query_metadata(x) for x in value]
    if isinstance(value,dict):return {k:without_query_metadata(v) for k,v in value.items() if k not in ['query','initial_query','retrieval_text','search_text_en','pdf_question_text']}
    return value

def solver_history(question,history):
    if input_mode(question)=='text':return copy.deepcopy(history)
    seed=retrieval_query(question);result=[]
    for index,item in enumerate(history):
        initial=item.get('tool')=='web_search' and (item.get('query')==seed or index==0)
        row=without_query_metadata(item) if initial else copy.deepcopy(item)
        if initial:row['query_provenance']='retrieval_only_seed_omitted_from_solver'
        result.append(row)
    return result

def literal_source_text(question):
    mode=input_mode(question)
    return question.get('verified_text','') if mode=='images_verified_text' else question.get('verified_text',question.get('text','')) if mode=='text' else None

def load_question(path):
    path=Path(path);question=json.loads(path.read_text(encoding='utf-8-sig'))
    allowed={'id','text','initial_query','retrieval_text','images','input_mode','target','verified_text'}
    if set(question)-allowed:raise ValueError('Unsupported question fields: '+', '.join(sorted(set(question)-allowed)))
    question['image_data']=[]
    for name in question.pop('images',[]):
        p=(path.parent/name).resolve();mime={'.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg'}.get(p.suffix.lower())
        if not mime:raise ValueError('Question images must be PNG or JPEG')
        question['image_data'].append('data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode())
    solver_question(question)  # Validate without changing the archived retrieval text.
    return question

def main():
    import argparse,hashlib
    parser=argparse.ArgumentParser(description='Offline preview of solver versus retrieval-only question data')
    parser.add_argument('--question',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();question=load_question(args.question)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    def save(name,value):(out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save('solver_question.json',solver_question(question))
    save('retrieval_input.json',{'initial_query':question.get('initial_query',''),'retrieval_text':question.get('retrieval_text',question.get('text',''))})
    save('input_manifest.json',{'solver_mode':input_mode(question),'image_count':len(question_images(question)),
        'image_data_url_sha256':[hashlib.sha256(im.encode()).hexdigest() for im in question_images(question)],
        'retrieval_fields_sent_as_question_text':False,'network_requests':0})
    print(json.dumps({'preview':str(out),'mode':input_mode(question),'images':len(question_images(question))}))

if __name__=='__main__':main()
