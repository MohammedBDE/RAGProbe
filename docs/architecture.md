# Architecture

## Code layout

| Path in `src/ragprobe` | Responsibility |
|---|---|
| `runner.py` | One evaluation: launch, ask, stop, score, store |
| `config.py`, `testset.py`, `models.py` | Input files and the contract with targets |
| `adapters/` | `http`, `python` and `command` ways to ask a question |
| `launch/`, `processes.py` | Starting an app and stopping its whole process tree |
| `metrics/` | One module per metric, plus aggregation |
| `judge/` | Provider interface, Claude provider, prompts, cache, reliability check |
| `storage/` | SQLite tables, repository, and the plain records everything else uses |
| `compare.py`, `gate.py` | Paired comparison and pass/fail rules |
| `generate.py`, `report.py`, `exchange.py` | Test set drafts, HTML reports, JSON export |
| `cli/`, `api/`, `dashboard/` | User interfaces, without evaluation logic |
| `demo/` | The built-in demo app |

## Life of a run

1. The config, test set, documents and judge credentials are checked. Mistakes surface before anything starts.
2. The app is launched and polled at `health_url`.
3. Questions are asked in parallel. Transient errors are retried with exponential backoff. Each answer is stored as it arrives, so an interrupted run keeps its data.
4. The app is stopped.
5. Local metrics are computed, then the judge metrics in parallel.

## Database

SQLite, by default in `.ragprobe/ragprobe.db`. Set `RAGPROBE_HOME` to move it.

```mermaid
erDiagram
    runs ||--o{ results : has
    results ||--o{ metric_scores : has
    runs {
        text id PK
        text target_name
        text status "running, completed, failed, interrupted"
        text testset_hash
        json config_snapshot "without secrets"
        text git_commit
        text judge_model
        text judge_prompt_version
    }
    results {
        int id PK
        text run_id FK
        text question_id "unique per run"
        text answer
        json contexts
        json citations
        json raw_output
        real latency_ms
        real cost_usd
    }
    metric_scores {
        int id PK
        int result_id FK
        text metric "unique per result"
        real value
        text status "ok, not_applicable, error"
        text reason
        json details
    }
    judge_cache {
        text key PK "hash of model, settings, prompt and input"
        json response
    }
    judge_checks {
        int id PK
        text judge_model
        real accuracy
        real kappa
    }
```

- Questions are copied into `results`, so editing a test set does not change old runs.
- Averages are not stored. They are computed from `metric_scores`, so the two cannot disagree.
- `PRAGMA user_version` holds the schema version. A database from another version is refused, not migrated.

## Adding things

- **A judge provider:** implement `JudgeProvider` (`judge/base.py`), return it from `create_judge`, and add its name to `JudgeConfig.provider`.
- **A metric:** implement `Metric` (`metrics/base.py`) and add it to `build_metrics` in `runner.py`.
- **A judge prompt change:** bump the version in `judge/prompts.py`. Scores from different versions are not comparable.
