# ETH Exam Harness

Compare how one language model answers the same engineering questions with different tools. The solver saves an initial answer, checks specific uncertainties and records the result of each action. Each condition generates its own draft. A difference in scores can therefore reflect differences in initial answers as well as tool use.

This research project by Qiaoyuan Zheng and Yiqu Yang is independent of the model providers. It contains synthetic examples, the solver and its tests. Exam papers, private rubrics, run histories, provider credentials and third-party grading software are excluded.

## Choose a condition

| CLI name | Initial answer | Containerized code | Web | Additional reviews |
| --- | --- | --- | --- | --- |
| `direct` | Submit immediately | No | No | None |
| `code_only` | Save draft | Optional | No | None |
| `code_search` | Save draft | Optional | Yes | None |
| `full` | Save draft | Optional | Yes | Independent solver and critic |

The main solver uses LangGraph to choose follow-up actions. Search starts with the supplied query or available question text. It can send the full problem and code to Tavily. Search already returns page content. The solver may request additional material to address a gap. The example budget permits six searches and page reads combined, and up to eight code calls. The workflow screens evidence for relevance using the solver or TypeSafe Jev. In Full, the two reviewers use the same model as the solver. The independent reviewer does not see the draft. The critic does. The main solver decides whether to revise.

A tool can be available without being used. A failed verification can leave a usable draft. An initial generation failure can leave an empty submission. Inspect the run status before interpreting scores.

## Install and try it offline

Use Python 3.13 and a recent pip. Linux or WSL with a Linux Docker engine is recommended for code execution. The following commands use Bash from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[graph,pdf]"
exam-harness demo --output runs/demo
exam-compare --config examples/config.graph.multi-agent.json \
  --questions examples/question.graph-feedback.json \
  --arms direct code_only code_search full --workers 4 \
  --output runs/preview --dry-run
```

In Windows PowerShell, create the environment with `py -3.13 -m venv .venv` and run `.\.venv\Scripts\python.exe -m pip install ".[graph,pdf]"`. Use the executables in `.venv\Scripts` without activating the environment.

The demo uses simulated responses and writes `runs/demo/answers.json`. The dry run checks input structure and lists four planned attempts. Neither action sends requests, executes generated programs or measures model performance.

## Run a model

1. Copy `examples/config.graph.multi-agent.json` to `local.json` in the project root. Set `provider.model` to an exact deployment ID. Verify the HTTPS base URL, context window and generation settings with your provider. The included configuration targets Swiss AI. Other endpoints must support the streaming Chat Completions transport and the configured input and response formats.
2. Supply secrets via environment variables, using your shell or a secret manager. Store only variable names in the JSON. Never paste an API key into a tracked file. The defaults are `SWISSAI_API_KEY` for the solver, `TAVILY_API_KEY` for the search conditions and `TYPESAFE_API_KEY` for Jev. To skip Jev, set `evidence_filter` to `{"backend":"solver"}`.
3. Start with a direct request. This can incur provider charges.

```bash
exam-compare --config local.json --questions examples/question.graph-feedback.json \
  --arms direct --output runs/direct
```

For code-enabled runs, build and test the local runtime. The standard image supports Python, C++17, Java 17 and JavaScript. To include the scientific Python packages listed in `docker/requirements-scientific.txt`, replace `--target standard` with `--target scientific`.

```bash
docker build --target standard -t exam-code-runtime:0.1 docker
exam-harness smoke --config examples/config.json
exam-compare --config local.json --questions examples/question.graph-feedback.json \
  --arms direct code_only code_search full --workers 4 --output runs/comparison
```

Each worker manages one question and condition. Reviewers can make additional concurrent model requests. Reduce workers to respect provider quotas. Use a fresh output directory for each experiment. The default is one worker and Direct only.

## Supply your own problems

Pass one JSON file per independent scoring unit to `--questions`, separated by spaces. Each file needs a unique ID. For example:

```json
{
  "id": "part-1",
  "input_mode": "text",
  "text": "What is the sum of the integers from 1 through 10? Show the calculation.",
  "initial_query": "sum of consecutive integers arithmetic series"
}
```

For a visual question use `"input_mode": "images"`, an `images` array of relative PNG or JPEG names, a `target` object such as `{"label":"1.a"}`, and a suitable `initial_query` for retrieval. Store images under the question directory. Only use files you are authorized to share with the selected services. Include needed prior context in each independent unit. Do not pass a rubric or a solution to the solver.

## Read the output and grade separately

| File under the output directory | Contents |
| --- | --- |
| `summary.json` | Per-condition completion, degradation, duration, model and tool counters |
| `conditions.json` | Mapping from submission filenames to conditions. Keep separate from grading inputs. |
| `exports/submission-N.json` | Final answers in the form `{"answers":{"part-1":"..."}}`. Incomplete answers are omitted. |
| `<condition>/<id>/` | Local answer, run status, model calls and any tool artifacts |

A completed run returns 0 if every task submitted an answer and 2 if any were incomplete. A degraded run may still be complete. Summed task duration includes overlapping work and differs from elapsed wall time.

**Grading is an external step.** Give a separately installed grader the exported answers and your own question and rubric data. Map the question IDs into its expected schema. Keep the label map and trace directories private. Check missing IDs against the expected set before computing totals. No grading tool is imported or installed by this package. No model identity or condition field is included in the answer export.

## Data handling

Live runs can send question text, images, code and retrieved passages to third-party services. Generated logs and checkpoints can contain the full inputs and outputs. Keep runs outside the release package. Inspect the Git index before sharing changes. The repository uses an allowlist in `.gitignore`, so explicitly review and add any new public paths.

The executor starts disposable, non-root containers with resource limits, a read-only root filesystem and networking disabled. There is no host execution fallback. Use an isolated Docker host for untrusted generated programs. Treat model output and web text as untrusted data.

## Tests

```bash
python -m unittest discover -s tests
```

The tests use fixtures and mocked services. The Docker smoke test above executes real programs separately. No live provider keys are required for either check.

## License

The original solver code in this repository is released under the [MIT License](LICENSE). Third-party dependencies and external tools retain their own licenses. This license does not grant rights to exam materials or model outputs.

