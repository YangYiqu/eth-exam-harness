"""Prepare question text for search, without solving, translating or keyword planning."""
import re

EN=set('the a an for of to is are in with from given consider provide following each statement true false can be that it this which what how many choose mark only otherwise assume below depicted has have function functions running time array graph values letter precondition problems search tree dynamic programming used algorithm output outputs correct there occurencies occurrences frequencies frequency'.split())
OTHER=set('der die das den des dem ein eine einem einer eines und oder ist sind mit von für im am auf zu zur zum sie sich werden wird seien sei es lassen kann können folgende folgenden jeweils geben wählen betrachten wir dieser diesem aufgabe wahr falsch voraussetzung buchstabe häufigkeit werte laufzeit größe grössen größten folgenden unten dargestellten welche welcher angenommen ausgabe gibt verschiedene mögliche le la les une un des du et est sont avec pour dans donner choisir suivant suivante el los las una unos y es son con para siguientes'.split())
START=re.compile(r'\b(?:The following|The worst case|The edge weights|The original|The result returned|Consider the following|For each|Given |In a Binary|Dynamic Programming|Which of|We assume|Otherwise there|Choose possible|In how many|Below, choose|Values of|Assume that|Provide the|Asymptotic Running time|There are|The output|Mark \(only\)|A text of|Depicted below)')
FORMAT=re.compile(r'(?i)\b(?:Answer (?:original |printed )?response unit|Return ONLY its selected value|Return exactly one JSON|Return (?:only )?(?:the )?(?:answer )?(?:as )?JSON|In the final answers object|Required (?:task|answer) IDs|Do not group response IDs|Follow the question.s requested format|Use the complete original page context|Select the answer for \d|No explanation inside the selected-value string)\b')


def code_line(line):
    if re.match(r'\s*(?:[{}]\s*$|#include\b|(?:def|class|unsigned|void|int|long|float|double|bool|char|public|private|static)\b|(?:if|for|while)\s*\(|else\b|return\b)',line):return True
    if re.match(r'\s*[\w.:]+\s*(?:=|\+=|<<)',line):return True
    return bool(re.match(r'\s*[\w.:]+\s*\(',line) and (re.search(r'[;{}]',line) or line.rstrip().endswith('(')))


def language_scores(line):
    words=set(re.findall(r"[^\W\d_]+",line.lower()))
    other=len(words & OTHER)
    if re.search(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff]',line):other+=2
    return len(words & EN),other


def strip_admin(text):
    """Remove headers/interface boilerplate while preserving actual problem data."""
    kept=[]
    text=text.replace('\u00ad','')
    lines=text.splitlines();joined=[]
    for line in lines:
        if joined and re.search(r'[^\W\d_]{2,}-$',joined[-1]) and re.match(r'\s*[^\W\d_]{2,}',line) and not code_line(joined[-1]) and not code_line(line):
            joined[-1]=joined[-1][:-1]+line.lstrip()
        else:joined.append(line)
    for line in joined:
        line=line.strip()
        if not line:continue
        if code_line(line):kept.append(line);continue
        line=re.sub(r'(?i)You do not have to justify your answer\.?','',line)
        if re.fullmatch(r'(?i)Asymptotic\s+Running\s+time\s+of\s*f[f]?\s*:?',line):continue
        if re.search(r'ORIGINAL (?:QUESTION )?PDF (?:PHYSICAL )?PAGE\s+\d+',line,re.I):continue
        if re.match(r'(?i)^(?:EXAM|EXAMINATION|COURSE|MODULE|DATE|UNIVERSITY|INSTITUTION|PAGE)\s*[:#]',line):continue
        if re.search(r'(?i)\b(?:prüfung|examination|exam|Informatik|ETH|D-ITET)\b',line) and re.search(r'\d+/\d+|\d+[./-]\d+[./-]\d{2,4}',line):continue
        if re.fullmatch(r'(?i)(?:Informatik(?:\s+(?:[IVX]+|\d+))?|ETH(?: Zürich| Zurich)?|D-ITET)',line):continue
        if re.match(r'(?i)^Aufgabe\s+\d+\s*:',line):continue
        cut=FORMAT.search(line)
        if cut:line=line[:cut.start()].strip()
        if not line:continue
        line=re.sub(r'\(\s*\d+\.[a-z]+(?:\.\d+)?\s*\)\s*(?:/\s*\d+\s*P)?','',line,flags=re.I)
        line=re.sub(r'^\s*/?\s*\d+\s*P\s*','',line)
        # Administrative instructions printed on the cover/page are not question content.
        if re.search(r'(?i)Moodle|Legi-Nummer|Unterschrift|examination time|Prüfungszeit',line):continue
        if line.strip():kept.append(line.strip())
    # Remove wrapped answer-style prose without touching literals inside programs.
    result=[];prose=[]
    def flush():
        if prose:
            block='\n'.join(prose)
            result.extend(re.sub(r'(?i)You\s+do\s+not\s+have\s+to\s+justify\s+your\s+answer\.?','',block).splitlines())
            prose.clear()
    for line in kept:
        if code_line(line):flush();result.append(line)
        else:prose.append(line)
    flush()
    return '\n'.join(result)


def english_preferred(text):
    """Select recognizable bilingual blocks; explicit search_text_en is authoritative.

    This fallback handles labelled/inline and line-wrapped translations. Unknown
    language identification is never presented as verified translation.
    """
    source=strip_admin(text);lines=source.splitlines();prepared=[];other_seen=False;english_seen=False
    for line in lines:
        if code_line(line):prepared.append((line,0,0));continue
        # Prefer an English half after a language separator, not an arithmetic '/'.
        for m in list(re.finditer(r'/\s*(?=[A-Za-z])',line))[::-1]:
            left,right=line[:m.start()],line[m.end():]
            en,de=language_scores(right);_,left_other=language_scores(left)
            if en>0 and (left_other>0 or START.match(right) or re.match(r'(?i)(?:en(?:glish)?\s*:|true\b|false\b|precondition\b|letter\b|occurencies\b)',right)):
                line=right;other_seen=True;break
        # Examples: "German prompt. Consider the following program code".
        match=START.search(line)
        if match and match.start()>0:
            _,foreign=language_scores(line[:match.start()])
            if foreign>0:line=line[match.start():];other_seen=True
        line=re.sub(r'(?i)^(?:English|EN)\s*:\s*','',line)
        en,de=language_scores(line)
        if en>de and (en>=2 or START.match(line)):english_seen=True
        if de>en and de>0:other_seen=True
        prepared.append((line,en,de))
    bilingual=other_seen and english_seen
    kept=[];state='unknown';removed=0
    for line,en,de in prepared:
        if bilingual:
            if re.match(r'(?i)^(?:German|Deutsch|DE|French|Français|FR|Español|ES)\s*:',line):state='other';removed+=1;continue
            if en>de and en>0:state='en'
            elif de>en and de>0:state='other'
            # Programming-language blocks and mathematical expressions are language-neutral.
            neutral=code_line(line) or (bool(re.search(r'[{};]|(?:[=<>ΘΣ∑√]|\d)',line)) and not (de>en and de>0))
            if state=='other' and not neutral:removed+=1;continue
        kept.append(line)
    result='\n'.join(kept)
    return result,{'language_selection':'heuristic_english_blocks' if bilingual else 'single_or_unidentified_language',
                   'removed_non_question_lines':removed,'requires_source_review':bilingual}


def query_from_packet(packet, focused_context):
    explicit=packet.get('search_text_en')
    if explicit:
        text=strip_admin(explicit);audit={'language_selection':'explicit_english_source','requires_source_review':False}
    else:
        contexts=list(dict.fromkeys(focused_context(t.get('context','').strip(),packet['tasks']) for t in packet['tasks']
                         if t.get('context','').strip() and not t['context'].startswith('Use the complete original page context')))
        questions=list(dict.fromkeys(t.get('question','').strip() for t in packet['tasks'] if t.get('question','').strip()))
        # Do not make wrapper instructions the query when the real source context exists.
        blocks=contexts+[q for q in questions if strip_admin(q)]
        text,audit=english_preferred('\n'.join(blocks) if blocks else packet.get('shared_context',''))
    text=re.sub(r'\s+',' ',text).strip()
    return text[:2000].rstrip(),dict(audit,query_truncated=len(text)>2000,original_chars=len(text))
