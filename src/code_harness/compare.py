"""Run independent solver conditions and export only final answers for external grading."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import re

from .matrix import ANSWER_PROMPT, counts, dispatch, read_submission, work_solver
from .matrix_prepare import load, save
from .question_input import load_question

ARMS = ("direct", "code_only", "code_search", "full")


def arm_config(base, arm):
    if arm not in ARMS:
        raise ValueError("Unsupported condition")
    config = deepcopy(base)
    config["initial_answer_prompt"] = ANSWER_PROMPT
    config.setdefault("multi_agent", {})["enabled"] = arm == "full"
    if arm in ("direct", "code_only"):
        config.setdefault("budgets", {})["web"] = 0
        config["web"] = {"enabled": False}
        config.pop("evidence_filter", None)
    elif not config.get("web", {}).get("enabled") or config.get("budgets", {}).get("web", 6) <= 0:
        raise ValueError("Search conditions require enabled web access and a positive budget")
    if arm == "direct":
        config["budgets"]["code"] = 0
    elif config.get("budgets", {}).get("code", 8) <= 0:
        raise ValueError("Code conditions require a positive code budget")
    return config


def tasks_for(files, arms, root, provider):
    seen = set()
    tasks = []
    for path in files:
        path = path.resolve()
        raw = load(path)
        for image in raw.get("images", []):
            if not (path.parent / image).resolve().is_relative_to(path.parent):
                raise ValueError("Question images must stay inside the question directory")
        identity = load_question(path)["id"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", identity) or identity.endswith("."):
            raise ValueError("Use a short alphanumeric question ID with dots, underscores or hyphens")
        if identity.casefold() in seen:
            raise ValueError("Repeated question ID")
        seen.add(identity.casefold())
        for arm in arms:
            tasks.append(dict(key=arm + "/" + identity, model_id="solver",
                              model={"provider": provider}, condition=arm,
                              job={"id": identity, "dependencies": [], "question_file": path.name},
                              exam_root=path.parent, folder=root / arm / identity, depends=[]))
    return tasks


def run(files, config, root, arms, workers, dry_run=False):
    if not files or not arms or len(set(arms)) != len(arms) or not 1 <= workers <= 32:
        raise ValueError("Choose unique conditions, at least one input, and 1 to 32 workers")
    if set(config) - {"provider", "executor", "web", "budgets", "evidence_filter", "multi_agent"}:
        raise ValueError("Use a graph configuration, without grading or replay settings")
    configs = {arm: arm_config(config, arm) for arm in arms}
    tasks = tasks_for(files, arms, root, config["provider"])
    print(f"{len(tasks)} attempts, up to {workers} concurrent workers", flush=True)
    if dry_run:
        for task in tasks:
            print(task["key"])
        return 0
    api = config["provider"]
    if not api.get("model") or api["model"].startswith("REPLACE_"):
        raise ValueError("Set the model ID in your local configuration")
    for section in [api] + ([config["web"]] if {"full","code_search"}.intersection(arms) else []):
        if not os.getenv(section["api_key_env"]):
            raise ValueError("Missing provider or search environment variable")
    root.mkdir(parents=True, exist_ok=False)

    def solve(task):
        return work_solver(task, configs[task["condition"]])

    def progress(task, state, done):
        print(f"{len(done)}/{len(tasks)} {task['key']} {state['status']}", flush=True)

    states = dispatch(tasks, solve, workers, workers, update=progress)
    summary = {}
    for index, arm in enumerate(arms, 1):
        answers = {}
        for task in tasks:
            if task["condition"] != arm:
                continue
            sub = read_submission(task["folder"])
            state = states[task["key"]]
            summary[task["key"]] = {
                "status": state["status"], "complete": sub["complete_response"],
                "degraded": state.get("degraded", False),
                "seconds": state.get("elapsed_seconds"), **counts(task["folder"])
            }
            if sub["complete_response"]:
                answers[task["job"]["id"]] = sub["answer"]
        save(root / "exports" / f"submission-{index}.json", {"answers": answers})
    save(root / "summary.json", summary)
    save(root / "conditions.json", {f"submission-{n}.json": a for n, a in enumerate(arms, 1)})
    return 0 if all(row["complete"] for row in summary.values()) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--questions", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=["direct"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    return run(options.questions, load(options.config), options.output,
               options.arms, options.workers, options.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
