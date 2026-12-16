"""Exact runtime inputs and conservative evidence metadata, independent of exams."""
import ast
import copy
import hashlib
import json
import re

PYTHON_MODULES = sorted('__future__ array ast bisect builtins cmath collections contextlib copy csv dataclasses datetime decimal enum fractions functools heapq io itertools json math numbers operator os pprint random re statistics string struct sys textwrap time types typing unittest warnings'.split())

KINDS = ['array', 'mapping', 'hash_table', 'graph', 'program', 'calculation', 'table']


def _schema(value):
    if value is None:return {'type':'null'}
    if isinstance(value,bool):return {'type':'boolean'}
    if isinstance(value,int):return {'type':'integer'}
    if isinstance(value,float):return {'type':'number'}
    if isinstance(value,str):return {'type':'string'}
    if isinstance(value,list):
        rules={json.dumps(_schema(v),sort_keys=True):_schema(v) for v in value}
        return {'type':'array','items':next(iter(rules.values())) if len(rules)==1 else {'anyOf':list(rules.values())} if rules else {}}
    if isinstance(value,dict):
        if any(not isinstance(k,str) for k in value):raise ValueError('JSON object field names must be strings')
        return {'type':'object','properties':{k:_schema(v) for k,v in value.items()},'required':list(value),'additionalProperties':False}
    raise ValueError('Runtime input must contain JSON values only')


def runtime_input(data, python_packages=()):
    """The sole serializer used by generation, audits, execution and repair."""
    if not isinstance(data,dict):raise ValueError('Runtime stdin root must be a JSON object')
    text=json.dumps(data,ensure_ascii=False,allow_nan=False)
    environment = {'python_modules':PYTHON_MODULES,'third_party_packages':False,'package_installation':False}
    if python_packages:
        environment['preinstalled_python_packages'] = sorted(set(python_packages))
        environment['third_party_packages'] = True
    return {'runtime_environment':environment,'stdin_json':text,'stdin_root_keys':list(data),'stdin_schema':_schema(data),
            'stdin_sha256':hashlib.sha256(text.encode('utf-8')).hexdigest(),
            'stdin_protocol':'flat-json-v1: ONLY stdin_json contents are sent to stdin; context fields are NOT a wrapper'}


def failure_context(program,contract,result,stage,detail):
    stderr=result.get('stderr') or ''
    tail=next((line.strip() for line in reversed(stderr.splitlines()) if line.strip()),detail)
    signature=hashlib.sha256((stage+'\n'+contract['stdin_sha256']+'\n'+tail).encode()).hexdigest()
    return {'stage':stage,'problem':detail,'failed_program':copy.deepcopy(program),
            **copy.deepcopy(contract),'actual_tool_return':copy.deepcopy(result),'failure_signature':signature,
            'instruction':'Repair the failed program using the EXACT stdin_json and actual stderr/stdout. Do not change original inputs or just repeat the failed access. Context fields are not stdin keys.'}


def validate_program_interface(program,contract):
    """Conservative Python check for literal keys on directly loaded stdin roots.

    Other languages, dynamic keys and helper calls remain runtime/audit checks.
    Branch-local bindings never leak into another branch or lexical scope.
    """
    if program['language']!='python':return
    root_keys=set(contract['stdin_root_keys'])
    def loaded(node):
        return isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='json' and (
            node.func.attr=='load' and len(node.args)==1 and ast.unparse(node.args[0]) in ('sys.stdin','sys.stdin.buffer') or
            node.func.attr=='loads' and len(node.args)==1 and ast.unparse(node.args[0]) in ('sys.stdin.read()','sys.stdin.buffer.read()','input()'))
    def reads_stdin(node):
        return (isinstance(node,ast.Call) and (loaded(node) or ast.unparse(node.func) in
                ('sys.stdin.read','sys.stdin.readline','sys.stdin.readlines','sys.stdin.buffer.read','input')))
    def inspect(node,known):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda,
                            ast.ListComp,ast.SetComp,ast.DictComp,ast.GeneratorExp)):return
        if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id in known and isinstance(node.slice,ast.Constant) and isinstance(node.slice.value,str):
            key=node.slice.value;keys=known[node.value.id]
            if isinstance(node.ctx,ast.Store):keys.add(key)
            elif isinstance(node.ctx,ast.Load) and key not in keys:
                raise ValueError('Unknown stdin root key '+repr(key)+'; actual root keys are '+repr(sorted(root_keys))+'. Read stdin_json itself, not a context wrapper.')
        for child in ast.iter_child_nodes(node):inspect(child,known)
    def scope(statements,known=None):
        known=dict(known or {})
        for statement in statements:
            if isinstance(statement,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                scope(statement.body);continue
            if isinstance(statement,(ast.If,ast.For,ast.While,ast.With,ast.Try,ast.AsyncFor,ast.AsyncWith)):
                # Check each branch separately; conservatively forget bindings afterwards.
                for field,value in ast.iter_fields(statement):
                    if isinstance(value,list) and value and isinstance(value[0],ast.stmt):scope(value,{k:set(v) for k,v in known.items()})
                    elif isinstance(value,ast.expr):inspect(value,known)
                known={};continue
            inspect(statement,known)
            if isinstance(statement,(ast.Assign,ast.AnnAssign)):
                value=statement.value;targets=statement.targets if isinstance(statement,ast.Assign) else [statement.target]
                keys=set(root_keys) if loaded(value) else known.get(value.id) if isinstance(value,ast.Name) else None
                for target in targets:
                    if isinstance(target,ast.Name):
                        if keys is None:known.pop(target.id,None)
                        else:known[target.id]=keys
    tree=ast.parse(program['code'])
    if not any(reads_stdin(node) for node in ast.walk(tree)):
        raise ValueError('Python verification must read the provided stdin JSON with json.load(sys.stdin), sys.stdin.read()/buffer.read(), or input(); split reading/parsing is allowed. Do not print an independent constant result.')
    available_modules = set(PYTHON_MODULES)
    available_modules.update(contract.get('runtime_environment', {}).get('preinstalled_python_packages', ()))
    for node in ast.walk(tree):
        modules=[a.name.split('.')[0] for a in node.names] if isinstance(node,ast.Import) else [node.module.split('.')[0] if node.module else ''] if isinstance(node,ast.ImportFrom) else []
        if any(module not in available_modules for module in modules):
            raise ValueError('Unsupported Python import '+repr(modules)+'; use the declared Python modules or preinstalled packages. Do not install packages.')
    scope(tree.body)
    validate_literal_input_uses(tree,json.loads(contract['stdin_json']))


def validate_literal_input_uses(tree,stdin):
    """Conservative alias tracking for known input paths; never invents numeric values."""
    unknown=object()
    def resolve(node,known):
        if isinstance(node,ast.Constant):return node.value
        if isinstance(node,ast.Name):return known.get(node.id,unknown)
        if isinstance(node,ast.Call) and ast.unparse(node.func) in ('json.load','json.loads'):
            if node.args and ast.unparse(node.args[0]) in ('sys.stdin','sys.stdin.buffer','sys.stdin.read()','sys.stdin.buffer.read()','input()'):return copy.deepcopy(stdin)
        if isinstance(node,ast.Subscript) and isinstance(node.slice,ast.Constant):
            parent=resolve(node.value,known);key=node.slice.value
            if isinstance(parent,dict) and isinstance(key,str):
                if key not in parent:
                    if isinstance(node.ctx,ast.Load):raise ValueError('Unknown nested stdin key '+repr(key)+' in '+ast.unparse(node.value)+'; actual keys: '+repr(sorted(parent)))
                    return unknown
                return parent[key]
            if isinstance(parent,list) and isinstance(key,int) and -len(parent)<=key<len(parent):return parent[key]
        return unknown
    def inspect(node,known):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda,ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp)):return
        if isinstance(node,ast.Subscript) and isinstance(node.ctx,ast.Load):resolve(node,known)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.args:
            value=resolve(node.args[0],known)
            if node.func.id in ('float','int') and isinstance(value,str):
                try:float(value) if node.func.id=='float' else int(value)
                except ValueError:raise ValueError('Cannot convert symbolic/unit-bearing stdin value '+repr(value)+' directly to '+node.func.id+'. Derive known numbers or explicitly parse stated units; preserve unresolved symbols, never invent values.')
            if node.func.id=='eval' and isinstance(value,str):
                try:ast.parse(value,mode='eval')
                except SyntaxError:raise ValueError('Invalid dynamic input expression '+repr(value)+'. Do not eval mathematical notation as Python; explicitly implement the stated expression.')
        for child in ast.iter_child_nodes(node):inspect(child,known)
    def scope(body,known=None):
        known=dict(known or {})
        for node in body:
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                scope(node.body);continue
            if isinstance(node,(ast.If,ast.For,ast.While,ast.With,ast.Try,ast.AsyncFor,ast.AsyncWith)):
                for field,value in ast.iter_fields(node):
                    if isinstance(value,list) and value and isinstance(value[0],ast.stmt):scope(value,known)
                    elif isinstance(value,ast.expr):inspect(value,known)
                known={};continue
            inspect(node,known)
            if isinstance(node,(ast.Assign,ast.AnnAssign)):
                value=resolve(node.value,known);targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                if any(isinstance(t,ast.Subscript) for t in targets):known={};continue
                for target in targets:
                    if isinstance(target,ast.Name):
                        if value is unknown:known.pop(target.id,None)
                        else:known[target.id]=value
    scope(tree.body)


def computed_fields(observation):
    """Read supported JSON observation layouts without rewriting the raw return."""
    nested=observation.get('observations')
    return nested if isinstance(nested,dict) else observation


def coverage_assessment(observation,grounded):
    """Self-reported coverage never becomes independently certified proof."""
    coverage=observation.get('coverage',computed_fields(observation).get('coverage'))
    result={'status':'unknown','permits_model_checked_evidence':False,'independent_proof':False,
            'reason':'Missing structured coverage metadata; observations may still be useful.'}
    # Also catch explicitly disclosed sampling in legacy prose outputs.
    prose=json.dumps({'coverage':coverage if not isinstance(coverage,dict) else coverage.get('limitations'),
                      'limitations':observation.get('limitations')},ensure_ascii=False)
    if not isinstance(coverage,dict) and re.search(r'(?i)\b(sample(?:s|d|ing)?|fixed values|empirical|random trials?)\b',prose):
        return dict(result,status='limited',reason='Output explicitly discloses sampling/fixed examples; it cannot establish a general claim.')
    if not isinstance(coverage,dict):return result
    method=coverage.get('method');scope=coverage.get('scope')
    if method=='sampling' or scope=='examples':return dict(result,status='limited',reason='Samples are observations, not complete verification.')
    requested=grounded.get('requested_scope','unknown')
    if requested not in ('given_inputs','all_cases','examples'):requested='unknown'
    if requested=='unknown':return dict(result,reason='Requested verification scope was not declared.')
    if requested=='all_cases' and (scope!='all_cases' or method not in ('exhaustive','symbolic')):
        return dict(result,status='limited',reason='A general goal requires exhaustive/symbolic coverage of its declared domain.')
    if requested=='given_inputs' and scope!='given_inputs':return result
    if method not in ('exact_calculation','exhaustive','symbolic'):
        return dict(result,reason='Unsupported or missing coverage method.')
    if coverage.get('complete') is not True:return dict(result,status='limited',reason='The computation does not claim complete coverage of the requested scope.')
    if not coverage.get('domain') or not coverage.get('basis'):
        return dict(result,reason='Coverage needs an explicit domain and computation/coverage basis.')
    limitations=coverage.get('limitations')
    if not isinstance(limitations,list) or any(not isinstance(x,str) for x in limitations):
        return dict(result,reason='Coverage limitations must be an explicit list of strings.')
    gaps=coverage.get('uncovered_cases',[])
    if not isinstance(gaps,list):return dict(result,reason='uncovered_cases must be a list when supplied.')
    if gaps:return dict(result,status='limited',reason='The computation declares uncovered cases inside its requested domain.')
    return dict(result,status='claimed_complete',permits_model_checked_evidence=True,
                declared_limitations=limitations,limitations_require_semantic_review=bool(limitations),
                reason='Coverage is claimed within the requested scope. Scope notes/limitations must also pass semantic audit; this is not an independent proof.')
