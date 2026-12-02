# review-bench

A zero-cost benchmark that evaluates and compares AI and static code review tools against the same pull-request diffs.

## Goal

Measure how accurately different reviewers catch known injected bugs **without** crying wolf on clean pull requests:

- **10 buggy PR diffs** in [`data/`](data/) covering `off_by_one`, `null_handling`, `sql_injection`, `race_condition`, `wrong_auth_check`, `resource_leak`, `path_traversal`, `command_injection`, `insecure_deserialization`, and `mutable_default`.
- **3 clean PR diffs** (`ground_truth: null`) in [`data/`](data/)—including safe pagination, retry logic, and parameterized SQL—to measure false positives.

---

## Project Structure

```text
review-bench/
├── data/                        # 13 JSON benchmark cases (10 buggy, 3 clean)
├── reviewbench/
│   ├── models.py                # Typed dataclasses: DiffSample, GroundTruth, Finding, metrics
│   ├── dataset.py               # JSON loader + schema validation
│   ├── diff_parser.py           # Unified diff '+' line-number parser
│   ├── cache.py                 # SHA-256 disk cache (.cache/responses/) for $0 reruns
│   ├── env.py                   # Zero-dependency .env loader
│   ├── scoring.py               # Proximity matching, Precision/Recall/F1, bug-type breakdown
│   ├── report.py                # Generates results.json and Markdown leaderboard
│   ├── runner.py                # Benchmark orchestration
│   ├── cli.py                   # CLI (`python -m reviewbench run`)
│   └── reviewers/
│       ├── base.py              # Abstract `Reviewer` class (`review(diff) -> list[Finding]`)
│       ├── __init__.py          # `@register_reviewer` plugin registry
│       ├── rule_based.py        # Offline regex + Python AST baseline ($0, no API)
│       ├── llm_base.py          # Shared JSON prompt, retry/backoff, and parser
│       ├── gemini.py            # Google Gemini free-tier adapter (`GEMINI_API_KEY`)
│       └── groq.py              # Groq free-tier adapter (`GROQ_API_KEY`)
└── tests/                       # Pytest suite (dataset, reviewers, scoring, CLI/reports)
```

---

## Design Choices

1. **Unified `git diff` inputs instead of raw files**
   Real reviewers evaluate *changes* (what was added vs. removed—for example, removing a `None` guard or `with pool.acquire()` context manager). Every dataset sample provides a standard unified diff and post-PR line numbers.

2. **Externalized SHA-256 disk cache (`$0` reruns)**
   [`ResponseCache`](reviewbench/cache.py) hashes `(reviewer.name, reviewer.version_tag, diff)` to `.cache/responses/<sha256>.json`. Once a diff is reviewed for a given reviewer and `version_tag`, rerunning the benchmark with the same reviewer, model, and prompt (for example, adjusting `--tolerance` or regenerating reports) reuses cached responses without additional API calls. Changing a model or prompt automatically updates `version_tag` and invalidates stale entries for that reviewer.

3. **Proximity-based 1-to-1 scoring**
   Reviewers often flag the `if` line or function signature adjacent to a bug. [`evaluate_sample`](reviewbench/scoring.py) matches findings by normalized file path within `±line_tolerance` lines (default `3`), picking the closest match as a single True Positive and counting extra/off-target findings as False Positives so `TP + FP = total_findings` and recall never exceeds `100%`.

4. **Clean diffs with realistic traps**
   Including a clean parameterized SQL query (`13_clean_sql_query.json`) and clean slice pagination (`11_clean_pagination.json`) penalizes naive pattern-matching tools that flag any `SELECT` or slice operation.

5. **Zero mandatory third-party runtime dependencies**
   Core HTTP, JSON, AST parsing, `.env` loading, and CLI run on Python 3.11+ standard library alone.

---

## Quickstart & Reproduction

### 1. Prerequisites & Install
- Python **3.11+**
- Install the package with the `[dev]` extra (which includes `pytest`):

```powershell
pip install -e ".[dev]"
```

- Optional free-tier API keys for LLM reviewers:
  - `GEMINI_API_KEY` (Google AI Studio free tier, default model `gemini-2.5-flash`)
  - `GROQ_API_KEY` (Groq free tier, default model `llama-3.3-70b-versatile`)

### 2. Configure API Keys (Never Commit Keys)
Copy `.env.example` to `.env` and fill in your keys (`.env` is gitignored):

```powershell
Copy-Item .env.example .env
```

Or export them in your shell:

```powershell
$env:GEMINI_API_KEY = "your_key_here"
$env:GROQ_API_KEY = "your_key_here"
```

Override models anytime via `REVIEWBENCH_GEMINI_MODEL` or `REVIEWBENCH_GROQ_MODEL`.

### 3. Run the Benchmark

Run all configured reviewers (unconfigured API adapters are skipped with a warning):

```powershell
python -m reviewbench run
```

Run specific reviewers or customize matching tolerance:

```powershell
python -m reviewbench run --reviewers rule_based gemini --tolerance 3
```

Note: `--reviewers rule_based gemini` requires `GEMINI_API_KEY` to be set, unless you run with `--skip-unconfigured` (or omit `--reviewers` so unconfigured adapters are skipped automatically).

Useful flags:
- `--skip-unconfigured` — skip explicitly selected reviewers whose API keys are missing (overridden by `--strict` if both are set)
- `--no-cache` — bypass disk cache and re-query reviewers live
- `--strict` — fail immediately on missing keys or API errors (takes precedence over `--skip-unconfigured`)
- `--output-dir path` — write `results.json` and `report.md` elsewhere
- `python -m reviewbench list-reviewers` — show registered adapters

Outputs are written to:
- `results/results.json` — machine-readable leaderboard, metrics, and per-sample findings
- `results/report.md` — Markdown leaderboard, bug-type recall matrix, and sample outcomes

### 4. Run Tests

Run: pytest

```powershell
python -m pytest -v
```

---

## Adding a New Reviewer

Subclass `Reviewer` and decorate it with `@register_reviewer("my_tool")`, then import it in `reviewbench/reviewers/__init__.py`:

```python
from reviewbench.models import Finding
from reviewbench.reviewers import Reviewer, register_reviewer


@register_reviewer("my_tool")
class MyToolReviewer(Reviewer):
    @property
    def version_tag(self) -> str:
        return "my_tool:v1"

    def review(self, diff: str) -> list[Finding]:
        # Call your CLI/API/linter and return Finding(file, line, message) items.
        return []
```

Disk caching, scoring, CLI selection (`--reviewers my_tool`), and leaderboard reporting work automatically.

---

## Benchmark Limitations

- **Small synthetic corpus (13 diffs):** Designed for fast, zero-cost iteration and clear comparison—not a statistically exhaustive measure across large multi-file repositories.
- **Single-bug-per-diff assumption:** Each buggy sample labels one primary injected defect; multi-bug interactions across modules are out of scope.
- **Python-centric samples:** Current diffs and AST rules target Python; adding JS/Go/TS samples is supported by the JSON schema but requires language-appropriate static rules.
- **Location-based matching without semantic judging:** Proximity matching checks *where* a finding points (`file` + `±N` lines), not whether the explanation text accurately diagnoses the root cause.
- **LLM API drift:** Free-tier hosted models can be updated or rate-limited by providers; keep `.cache/` during comparative experiments so reruns stay deterministic and `$0`.
