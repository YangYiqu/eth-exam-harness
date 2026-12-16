"""Frozen direct-answer replay for controlled, code-only post-draft experiments."""
import copy,hashlib,json,re
from functools import lru_cache
from pathlib import Path

def validate_config(value):
 if value is None:return
 if not isinstance(value,dict) or set(value)!={'root','frozen_sha256','config_sha256'}:raise ValueError('baseline_replay requires root and exact frozen/config SHA256 hashes')
 if not isinstance(value['root'],str) or not value['root'].strip():raise ValueError('Invalid baseline root')
 for key in ['frozen_sha256','config_sha256']:
  if not isinstance(value[key],str) or not re.fullmatch('[0-9a-f]{64}',value[key]):raise ValueError('Invalid baseline hash')

@lru_cache(maxsize=4)
def frozen_source(root,frozen_sha,config_sha):
 root=Path(root);raw=(root/'FROZEN_SUBMISSIONS.json').read_bytes();cfg=(root/'CONFIG.json').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=frozen_sha or hashlib.sha256(cfg).hexdigest()!=config_sha:raise ValueError('Baseline frozen answers or configuration changed')
 return json.loads(raw),json.loads(cfg)

def load_baseline(task,config):
 settings=config.get('baseline_replay')
 if not settings or task.get('condition')!='code_only':return None
 validate_config(settings)
 root=(task['exam_root'].parents[1]/settings['root']).resolve()
 submissions,baseline_config=frozen_source(str(root),settings['frozen_sha256'],settings['config_sha256'])
 exam=task['exam_root'].name;model=task['model']['id'];identity=task['job']['id'];key='/'.join([exam,model,'direct',identity])
 deployment=next(m['provider']['model'] for m in baseline_config['models'] if m['id']==model)
 if deployment!=task['model']['provider']['model']:raise ValueError('Baseline deployment differs from code-only model')
 if hashlib.sha256((task['exam_root']/'source/questions.pdf').read_bytes()).digest()!=hashlib.sha256((root/'exams'/exam/'source/questions.pdf').read_bytes()).digest():raise ValueError('Baseline original question PDF differs')
 folder=root/'answers'/exam/model/'direct'/identity;state=json.loads((folder/'RUN_STATE.json').read_text(encoding='utf-8-sig'))
 previous_path=folder/'attempts'/f"{state['attempt']:03d}"/'OWN_PREVIOUS_ANSWERS.json'
 context=json.loads(previous_path.read_text(encoding='utf-8-sig'))
 record=copy.deepcopy(submissions[key]);complete=bool(record.get('submitted') and record.get('complete_response'))
 return {'source_key':key,'source_root':str(root),'submission':record,'initial_answer':record['answer'] if complete else None,
         'own_previous_answers':context,'frozen_sha256':settings['frozen_sha256'],
         'related_submissions':{d:copy.deepcopy(submissions['/'.join([exam,model,'direct',d])]) for d in task['job']['dependencies']}}
