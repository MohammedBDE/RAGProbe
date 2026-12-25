# RAGProbe

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Claude API](https://img.shields.io/badge/Judge-Claude%20API-D97757?logo=anthropic&logoColor=white)](https://www.anthropic.com/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/Storage-SQLite-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://github.com/MohammedBDE/RAGProbe)
[![CI](https://github.com/MohammedBDE/RAGProbe/actions/workflows/ci.yml/badge.svg)](https://github.com/MohammedBDE/RAGProbe/actions/workflows/ci.yml)

RAGProbe runs a test set against any RAG application, measures answer quality in Arabic, Hebrew and English, and fails the pull request when quality drops.

![Quality of CiteLens AI on 12 basic and 29 harder questions. Correctness falls from 100% to 86.2% and recall@5 from 100% to 82.6%.](docs/images/benchmark-metrics.svg)

These are real runs against [CiteLens AI](https://github.com/MohammedBDE/CiteLens-AI). See [Results](#results) for the full numbers and how far to trust them.

## How it works

```mermaid
flowchart LR
    CLI[CLI] --> Runner
    CI[GitHub Actions] --> CLI
    Runner -->|starts, waits, always stops| App[Your RAG app]
    Runner -->|http, python or command adapter| App
    Runner --> Metrics
    Metrics --> Judge[LLM judge]
    Judge <--> Cache[(Judge cache)]
    Runner --> DB[(SQLite)]
    DB --> Dashboard[Streamlit dashboard]
    DB --> Report[HTML report]
    DB --> API[Read-only API]
    DB --> Gate[Compare and gate]
```

Your application stays untouched. RAGProbe talks to it from outside and never writes to its repository.

## Quick start

You need Python 3.11 or newer. The repository includes a small demo app and a test set in three languages, so this works without an API key:

```bash
pip install -e ".[dashboard]"
ragprobe run --target configs/demo.yaml --no-judge
ragprobe dashboard
```

![The dashboard: every metric of a run with the number of questions behind it](docs/images/dashboard.jpg)

The screenshot shows the CiteLens run on the harder questions. The demo app contains no language model. It finds passages with BM25 and returns the best matching sentence, and it gets some questions wrong, so there is something to look at.

To add the judge metrics, copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, and leave out `--no-judge`. The judge calls a paid API. Each run prints its approximate judge cost, and repeated answers come from a cache.

With Docker:

```bash
docker compose run --rm cli run --target configs/demo.yaml --no-judge
docker compose up dashboard
```

## Connect your app

Describe the app in a YAML file. The adapter says how to ask a question; the optional `launch` section says how to start the app.

```yaml
name: my-app
testset: data/my-app.jsonl
docs_dir: ../my-app/documents # optional: lets citations be checked against the originals
k: 5

adapter:
  type: http
  url: http://localhost:5000/ask

launch:
  cwd: ../my-app
  command: python app.py
  env_file: .env # relative to cwd; passed to the app, never stored
  health_url: http://localhost:5000/health
  startup_timeout: 60

metadata: # stored with every run
  model: my-model
  chunk_size: 300
  prompt_version: v2
```

| Adapter | Settings | How it is called |
|---|---|---|
| `http` | `url`, `headers`, `timeout` | POST `{"question": "..."}`, JSON response |
| `python` | `target: package.module:ask`, `path` | `ask(question)` returns a dict, in RAGProbe's own process |
| `command` | `command`, `cwd`, `timeout` | question on stdin, JSON on stdout, one process per question |

All three return the same structure. Only `answer` is required:

```json
{
  "answer": "The fee is 60 shekels.",
  "contexts": [{"text": "...", "source": "guide.pdf", "page": 2}],
  "citations": [{"quote": "...", "source": "guide.pdf", "page": 2}],
  "usage": {"input_tokens": 900, "output_tokens": 40}
}
```

- List contexts best match first. Pages start at 1.
- `usage` enables cost per question. Send `cost_usd` in it, or set `pricing` (`input_per_mtok`, `output_per_mtok`) in the config. Without either, no cost is shown.
- Relative paths in a config start from the folder you run RAGProbe in.
- `${NAME}` inserts an environment variable. Stored configs keep the placeholder, not the value.
- In commands, `{python}` is the interpreter that runs RAGProbe.

RAGProbe stops the app when the run ends, fails or is interrupted with Ctrl+C. The app's output is saved in `.ragprobe/runs/<run id>/`. If something already answers at `health_url`, the run stops with an error, so you never test an old instance by accident.

If your app has no suitable interface, write a small bridge instead of changing the app. [examples/bridges/ai_pdf.py](examples/bridges/ai_pdf.py) does this for a Streamlit app, and [examples/bridges/supporthub.py](examples/bridges/supporthub.py) for a helpdesk API that needs a login. The SupportHub bridge creates a ticket for every question, so point it at a test database.

## Test sets

One JSON object per line:

```json
{"id": "q1", "question": "...", "reference_answer": "...", "reference_sources": [{"source": "guide.pdf", "page": 2}], "language": "ar", "tags": ["numeric"], "status": "reviewed"}
```

An empty `reference_sources` means the documents do not contain the answer and the app should say so.

`ragprobe generate-testset` drafts questions from your documents with an LLM and marks each one `needs_review`. Check them, correct them and set `reviewed`; `--reviewed-only` then ignores the rest.

## Commands

| Command | Purpose |
|---|---|
| `ragprobe run --target T [--testset S]` | Evaluate one target |
| `ragprobe run-all --configs configs/` | Evaluate every target in a folder and print a summary |
| `ragprobe runs` | List stored runs |
| `ragprobe compare RUN_A RUN_B` | Show what changed between two runs |
| `ragprobe gate --run R --baseline B --thresholds T` | Exit with 1 when a metric drops too far |
| `ragprobe report RUN_ID` | Write a static HTML report |
| `ragprobe export RUN_ID --out F` | Save a run as JSON, for example as a baseline |
| `ragprobe generate-testset --docs D --out F` | Draft a test set |
| `ragprobe label-template RUN_ID --out F` | Write answers to a CSV for a person to label |
| `ragprobe judge-check --labels F` | Compare the judge with human labels |
| `ragprobe dashboard`, `ragprobe serve` | Start the dashboard or the read-only API |

A run id can be shortened to any unique prefix. `compare`, `gate`, `report` and `label-template` also accept an exported JSON file.

## Metrics

Every metric is reported overall, per language and per tag, always with the number of questions behind it.

| Metric | How it is computed | What it does not tell you |
|---|---|---|
| `hit@k` | 1 if a reference page is among the first k contexts | Whether the right passage of that page was retrieved |
| `recall@k` | Share of reference pages among the first k contexts | Same as above; also depends on complete references |
| `mrr` | 1 / rank of the first context from a reference page | Anything about later contexts |
| `correctness` | The judge compares the answer with the reference: 0, 0.5 or 1, with a reason | It is a model's opinion. Check it with `judge-check` |
| `faithfulness` | The judge splits the answer into claims; the score is the share supported by the contexts | Whether the claims are true. Splitting varies between judges |
| `citation_accuracy` | Share of quotes found on the cited page | Whether the quote supports the answer |
| `citation_presence` | 1 if an answerable question got at least one citation | Whether the citation is any good |
| `semantic_similarity` | Cosine similarity of multilingual sentence embeddings | Facts: "opens at 9" and "opens at 10" look alike |
| `error_rate` | Share of questions the target failed to answer | Why. See the question's error |
| `latency_p50_ms`, `latency_p95_ms` | Measured by RAGProbe around each successful call | Server-side time. Includes the network and, for `command`, process startup |
| `cost_per_question_usd` | Reported by the target, or its tokens times `pricing` | Costs the target does not report |

Details that affect the numbers:

- **Failures are never hidden or turned into zeros.** Target errors count in `error_rate` and are left out of the other metrics. If the judge fails on a question, the metric is marked "not scored" there.
- **Citations** are compared after normalizing Arabic and Hebrew: diacritics and tatweel are removed, and alef, yaa and taa marbuta variants are unified. Longer quotes may differ slightly to allow for PDF extraction noise, but every number must match. Short quotes must match exactly. Without `docs_dir`, quotes are checked against the retrieved contexts only.
- **Sources** are matched by file name, ignoring folders and case.
- **Semantic similarity** is off by default because it installs PyTorch: `pip install -e ".[semantic]"`, then set `semantic_similarity: true`.
- **Comparisons** use only questions that both runs scored, so a change never comes from averaging different questions.

## How far can the judge be trusted?

Measure it before you quote `correctness`:

1. `ragprobe label-template RUN_ID --out data/human_labels.csv` writes the answers without the judge's scores.
2. A person fills in `human_label`: `incorrect`, `partially_correct` or `correct`. Aim for 30 to 50 answers, including bad ones.
3. `ragprobe judge-check --labels data/human_labels.csv` prints accuracy, Cohen's kappa with a 95% bootstrap interval, a confusion matrix and every disagreement.

Kappa corrects for agreement by chance, which matters when most answers are correct. The dashboard shows the latest check next to runs that used the same judge model and prompt.

## Quality gate in CI

[ci.yml](.github/workflows/ci.yml) evaluates the demo app on each pull request and compares it with [baselines/demo.json](baselines/demo.json), using [thresholds.yaml](configs/thresholds.yaml):

```yaml
metrics:
  hit@5: { max_drop: 0.05 }
  latency_p95_ms: { max_increase_pct: 25 }
  correctness: { max_drop: 0.05, min: 0.7 }
```

The gate also fails when a metric disappears or covers clearly fewer questions than the baseline. Otherwise, deleting hard questions would look like an improvement. Exit codes: 0 passed, 1 failed, 2 invalid input.

To accept a new quality level, run with `--export baselines/demo.json` and commit the file.

## Results

[CiteLens AI](https://github.com/MohammedBDE/CiteLens-AI), a RAG app that answers questions about PDFs with citations, measured on 25 December 2026 with two test sets ([config](configs/citelens.yaml)):

| Metric | [Basic questions](data/citelens.jsonl) | [Harder questions](data/citelens_hard.jsonl) |
|---|---|---|
| Correctness | 1.000 (12) | 0.862 (29) |
| Faithfulness | 1.000 (12) | 0.975 (29) |
| Citation accuracy | 1.000 (12) | 1.000 (29) |
| Hit@5 | 1.000 (11) | 0.870 (23) |
| Recall@5 | 1.000 (11) | 0.826 (23) |
| MRR | 0.848 (11) | 0.717 (23) |
| Median latency | 2.4 s (12) | 5.4 s (29) |

Correctness by language:

![The 29 harder questions, one tile each: 24 correct, 2 partially correct, 3 incorrect](docs/images/benchmark-outcomes.svg)

| Test set | Arabic | English | Hebrew |
|---|---|---|---|
| Basic | 1.000 (3) | 1.000 (6) | 1.000 (3) |
| Harder | 0.778 (9) | 0.875 (12) | 0.938 (8) |

The number of questions is in brackets. Retrieval metrics leave out questions the documents do not answer. CiteLens answered with `claude-opus-5` and the judge was `claude-opus-5-6`.

**What the harder set found:** 24 of 29 answers were correct, 2 partially correct and 3 incorrect. In all five misses, retrieval had not returned a page the full answer needed. CiteLens then said the documents did not cover the point, or answered only part of the question. All 8 calculation questions were correct, and it invented no answer to the 6 questions the documents do not answer.

**How far to trust these numbers:**

- The samples are small and cover two short documents, 12 pages in total. The differences between languages are too small to rank them.
- Each test set was run once.
- The judge has not been compared with human labels. As a rough check, it graded 11 deliberately wrong or incomplete answers and marked none of them correct.
- The PDFs are not included here, so the runs cannot be repeated from this repository alone.

[scripts/make_benchmark_charts.py](scripts/make_benchmark_charts.py) draws the charts from exported runs.

## Limitations

- **Small test sets are noisy.** With 20 questions, one question moves an average by 0.05. RAGProbe shows the number of questions but does not test for statistical significance.
- **The judge is a language model.** It can be wrong, may favour answers from related models, and may be weaker in Arabic or Hebrew than in English. `judge-check` covers correctness only; faithfulness has no human check yet.
- **References define the truth.** A wrong or incomplete reference penalizes a correct answer, and generated questions are often easier than what users ask.
- **Retrieval is scored per page.** Apps without page numbers can only be scored per file.
- **Latency depends on concurrency and the machine.** Set `execution.concurrency: 1` to measure an unloaded app, and only compare runs from the same machine.
- **Scanned PDFs need OCR first.** RAGProbe reads only text that is already in the file.
- **One question at a time.** Multi-turn conversations are not supported.
- **The dashboard and API have no login.** They listen on localhost by default. Stored runs contain your questions, passages and answers.
- **A forced kill skips cleanup.** Ending RAGProbe with `kill -9` or the Task Manager can leave the target app running.

## Development

```bash
pip install -e ".[dashboard,dev]"
pytest -n auto
```

`make lint` and `make format` run black and ruff. Tests never call a real LLM. The code layout and the database schema are described in [docs/architecture.md](docs/architecture.md).

## License

[MIT](LICENSE)
