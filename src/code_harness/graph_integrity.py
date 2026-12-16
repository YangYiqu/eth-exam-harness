"""Run identity, canonical evidence and runtime observation bookkeeping."""
import hashlib
import json
from pathlib import Path
import re


def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def bind_run(output,config,question,implementation_files):
    """Call before overwriting input metadata or resuming checkpoints."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    value={'config':digest(config),'question_and_image_bytes':digest(question),
           'implementation':{Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in implementation_files}}
    path=output/'RUN_BINDING.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=value:
        raise ValueError('Run identity changed (question/images/config/implementation); use a fresh output directory')
    if not path.exists():path.write_text(json.dumps(value,indent=2),encoding='utf-8')
    return value


def canonical_passage_id(passage):
    key=passage.get('hash') or hashlib.sha256(re.sub(r'\s+',' ',passage['text']).strip().encode()).hexdigest()
    return 'E_'+key[:24]


def has_observation(result):
    """An observation is NOT a semantic proof and does not automatically close a gap."""
    return result.get('status')=='completed' and result.get('exit_code')==0 and bool((result.get('stdout') or '').strip())


def exit_code_for_outcome(outcome):
    if outcome in ('answered_model_checked','answered'):return 0
    if outcome in ('answer_unverified','answered_with_open_gaps','answered_with_format_fallback','answered_degraded'):return 3
    return 2
