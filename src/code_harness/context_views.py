"""Deterministic, auditable context views; original submissions are never modified."""
import hashlib,json,re

def _line_parts(line):
    # Only ASCII-art rows: no scientific prose, numbers or symbolic variables.
    if any(c.isalnum() for c in line) or '\t' in line:return None
    tokens=re.split('( +)',line)
    fixed=tuple(' ' if re.fullmatch(' +',t or '!') else t for t in tokens)
    spaces=tuple(len(t) for t in tokens if re.fullmatch(' +',t or '!'))
    return fixed,spaces

def lossless_view(text):
    lines=text.splitlines(keepends=True);out=[];records=[];i=0
    while i<len(lines):
        a=_line_parts(lines[i]);b=_line_parts(lines[i+1]) if i+1<len(lines) else None
        if a is not None and b is not None and a[0]==b[0]:
            step=tuple(y-x for x,y in zip(a[1],b[1]));j=i+2
            while j<len(lines):
                c=_line_parts(lines[j]);k=j-i
                if c is None or c[0]!=a[0] or c[1]!=tuple(x+k*d for x,d in zip(a[1],step)):break
                j+=1
            if j-i>=4:
                record={'count':j-i,'tokens':list(a[0]),'spaces_at_row_zero':list(a[1]),'space_step_per_row':list(step)}
                marker='[[EXACT_ASCII_ROW_SERIES '+json.dumps(record,separators=(',',':'))+']]\n'
                if len(marker)<sum(map(len,lines[i:j])):
                    out.append(marker);records.append(record);i=j;continue
        out.append(lines[i]);i+=1
    value=''.join(out)
    if records:
        # Each directive is an exact reversible description of the original rows.
        value='[Lossless ASCII encoding: for each EXACT_ASCII_ROW_SERIES, row k=0..count-1 uses the listed tokens; each token " " expands to spaces_at_row_zero[i]+k*space_step_per_row[i] spaces. All other characters, row order and non-diagram prose are unchanged. This is answer formatting, not additional solution content.]\n'+value
    return value,{'method':'lossless_ascii_row_series' if records else 'unchanged','original_chars':len(text),'view_chars':len(value),'original_sha256':hashlib.sha256(text.encode()).hexdigest(),'series':len(records),'lossless':True}

def expand_series(record):
    rows=[]
    for k in range(record['count']):
        n=iter(a+k*b for a,b in zip(record['spaces_at_row_zero'],record['space_step_per_row']))
        rows.append(''.join(' '*next(n) if token==' ' else token for token in record['tokens']))
    return ''.join(rows)

def context_view(text,limit):
    compact,audit=lossless_view(text)
    if len(compact)<=limit:return compact,audit
    # Explicitly incomplete extractive context; never used to replace a graded target.
    note='\n[Context excerpt only: middle material omitted to fit the dependency budget; not a complete prior solution. Re-derive from original question images if needed.]\n'
    if limit<len(note):
        result='[Prior answer omitted: context budget.]'[:max(0,limit)]
        return result,dict(audit,method='context_omitted',view_chars=len(result),lossless=False)
    available=max(0,limit-len(note));left=available*2//3
    result=compact[:left]+note+(compact[-(available-left):] if available-left else '')
    return result,dict(audit,method='bounded_head_tail_of_context',view_chars=len(result),lossless=False)

def bounded_history(context,total_chars=12000):
    if not context:return {},{}
    limit=total_chars//len(context);views={};audits={}
    for key,value in context.items():
        item=dict(value);item['answer'],audits[key]=context_view(item.get('answer',''),limit)
        if not audits[key]['lossless']:item['context_is_excerpt']=True
        views[key]=item
    return views,audits
