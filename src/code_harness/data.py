"""Explicit input projection; private fields never enter a solver packet."""
import base64
import hashlib
import json
from pathlib import Path
from .question_input import solver_question


def strict_loads(raw):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Duplicate JSON key")
            result[k] = v
        return result
    def invalid(value):
        raise ValueError("Nonfinite JSON value")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def load(path):
    return strict_loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def asset_path(root, value):
    root = Path(root).resolve()
    p = (root / value).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError("Asset must be an existing file inside the dataset directory")
    return p


def packets(path):
    """Accept native tasks or existing exam parts; whitelist question-only fields."""
    source = load(path)
    root = Path(path).resolve().parent
    rows = source.get("tasks", source.get("parts"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset requires a non-empty tasks or parts array")
    groups, seen, search_queries, english_sources = {}, set(), {}, {}
    for row in rows:
        identity = row.get("id", row.get("part_id"))
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("Every task requires a unique non-empty id/part_id")
        seen.add(identity)
        group = str(row.get("group", row.get("problem_id", identity)))
        if not group:
            raise ValueError("Empty group")
        task = {"id": identity, "context": row.get("context", row.get("question_context", "")),
                "question": row.get("question", row.get("question_text", ""))}
        if not all(isinstance(task[k], str) for k in ("context", "question")):
            raise ValueError("Question and context must be strings")
        assets = []
        for value in row.get("question_images", []):
            p = asset_path(root, value)
            mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(p.suffix.lower())
            if not mime or p.stat().st_size > 10_000_000:
                raise ValueError("Question image must be PNG/JPEG under 10 MB")
            assets.append({"path": str(p), "mime": mime, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        task["images"] = assets
        for key in ['target','verified_text']:
            if key in row:task[key]=row[key]
        if not task["question"].strip() and not assets and not task.get('verified_text'):
            raise ValueError("Task needs question text or an image")
        groups.setdefault(group, []).append(task)
        english=row.get("search_text_en")
        if english is not None:
            if not isinstance(english,str) or not english.strip() or len(english)>30000:
                raise ValueError("search_text_en must be nonempty English source text under 30000 characters")
            if group in english_sources and english_sources[group]!=english:
                raise ValueError("Tasks in one group must use the same search_text_en")
            english_sources[group]=english
        query = row.get("search_query")
        if query is not None:
            if not isinstance(query, str) or not query.strip() or len(query) > 2000:
                raise ValueError("search_query must be a nonempty string of at most 2000 characters")
            if group in search_queries and search_queries[group] != query:
                raise ValueError("Tasks in one group must use the same explicit search_query")
            search_queries[group] = query
    result = []
    for group, tasks in groups.items():
        result.append({"group": group, "exam_id": source.get("exam_id", "unnamed"),
                       "shared_context": source.get("shared_context", ""), "tasks": tasks})
        if 'verified_shared_context' in source:
            if not isinstance(source['verified_shared_context'],str):raise ValueError('verified_shared_context must be text')
            result[-1]['verified_shared_context']=source['verified_shared_context']
        if group in search_queries:
            result[-1]["search_query"] = search_queries[group]
        if group in english_sources:
            result[-1]["search_text_en"] = english_sources[group]
    if not isinstance(source.get("shared_context", ""), str):
        raise ValueError("shared_context must be text")
    return result


def task_solver_question(task,packet,mode):
    if mode not in ('images','text','images_verified_text'):raise ValueError('Invalid input mode')
    question={'id':task['id'],'text':'\n\n'.join([packet.get('shared_context',''),task['context'],task['question']]),
        'input_mode':mode if task['images'] else 'text','image_data':['attached'] if task['images'] and mode!='text' else []}
    if 'target' in task:question['target']=task['target']
    if mode=='images_verified_text':
        if not isinstance(task.get('verified_text'),str) or not task['verified_text'].strip():raise ValueError('Every verified-text task needs verified_text')
        question['verified_text']='\n\n'.join([packet.get('verified_shared_context',''),task['verified_text']])
    return solver_question(question)

def readable_content(packet, mode="images"):
    """Human-readable questions; image IDs/hashes are provenance, not model inputs."""
    if mode not in ("images", "text", "images_verified_text"):
        raise ValueError("Input mode must be images, text or images_verified_text")
    lines = []
    assets = {}
    for task in packet["tasks"]:
        projected=task_solver_question(task,packet,mode)
        lines.extend(["QUESTION ID: " + task["id"],json.dumps(projected,ensure_ascii=False)])
        for asset in task["images"]:
            assets.setdefault(asset["sha256"], asset)
    blocks = [{"type": "text", "text": "\n\n".join(lines)}]
    if mode != "text":
        for index, asset in enumerate(assets.values(), 1):
            blocks.append({"type": "text", "text": "Attached question page " + str(index)})
            blocks.append({"type": "image_url", "image_url": {"url": "data:" + asset["mime"] +
                          ";base64," + base64.b64encode(Path(asset["path"]).read_bytes()).decode()}})
    return blocks if len(blocks) > 1 else blocks[0]["text"]


def user_content(packet,mode="images"):
    """Keep image locations paired with their task IDs; deduplicate repeated pages."""
    text = {"tasks": []}
    images = {}
    for task in packet["tasks"]:
        labels = []
        for a in task["images"] if mode!='text' else []:
            label = a["sha256"]
            labels.append(label)
            images.setdefault(label, a)
        text["tasks"].append(dict(task_solver_question(task,packet,mode),image_ids=labels))
    content = [{"type": "text", "text": json.dumps(text, ensure_ascii=False)}]
    for label, a in images.items():
        content.append({"type": "text", "text": "Question image " + label})
        content.append({"type": "image_url", "image_url": {
            "url": "data:" + a["mime"] + ";base64," + base64.b64encode(Path(a["path"]).read_bytes()).decode()}})
    return content if images else content[0]["text"]
