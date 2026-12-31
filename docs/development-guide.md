# Development Guide

## Developer Commands

On Linux/macOS (or Windows with GNU `make`):

| Command | Action |
|---|---|
| `make install` | `python -m pip install -e ".[dev]"` |
| `make test` | Run offline `pytest` suite |
| `make mock` | Run 30-item mock benchmark to `artifacts/local-mock` |
| `make compile` | Byte-compile `src/`, `app/`, `tests/`, and `run_benchmark.py` |
| `make check` | Run `compile`, `test`, and `mock` |
| `make viewer` | Start Streamlit trace viewer on `http://localhost:8501` |
| `make clean` | Delete `artifacts/local-mock`, `.pytest_cache`, and `__pycache__` |

On Windows PowerShell without `make`, run the equivalent `.venv\Scripts\python.exe` commands directly:

```powershell
.venv\Scripts\python.exe -m compileall -q src app tests run_benchmark.py
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe run_benchmark.py --mock --limit 30 --output artifacts/local-mock
.venv\Scripts\streamlit.exe run app/trace_viewer.py --server.port 8501
```

## Test Suite Overview

All tests live in `tests/` and run completely offline using `MockBackend`, `HashingEmbedder`, and synthetic fixtures (`src/data/fixture.json`):

| File | Coverage |
|---|---|
| `tests/test_arms_parsing.py` | Prompt/response parsing, JSON repair, label normalization, grounding checks, Stage 1 scaffold filtering |
| `tests/test_comparisons.py` | Holm adjustment, paired bootstrap intervals, paired arm comparisons, two-model scale contrast |
| `tests/test_data_store.py` | DuckDB schema, run isolation, caching round-trips, thread safety |
| `tests/test_kg_retriever.py` | Hybrid scoring, hop expansion, source exclusion, boundary target masking, graph serialization |
| `tests/test_leakage.py` | Self-retrieval prevention and Jaccard near-duplicate exclusion across splits |
| `tests/test_metric_recompute.py` | End-to-end mock benchmark verification against raw DuckDB SQL recomputation and Streamlit smoke test |
| `tests/test_metrics.py` | Macro-F1, abstention F1, BFR@k, survival curve, exact McNemar test, deterministic bootstrap |
| `tests/test_pipeline.py` | Cache resumption, live-result protection on `--mock`, multi-model coexistence, trace viewer rendering |
| `tests/test_sentic_enricher.py` | SenticNet 9 lookup, lemmatization, Hourglass averaging, entity masking rules |

## Adding or Modifying Prompts and Arms

- All system/user prompt strings live in `src/prompts.py`.
- `MockBackend` matches prompt system strings (`prompts.MERGE_SYSTEM`, `prompts.EXTRACT_SYSTEM`, `prompts.STAGE_ONE_SYSTEM`, `prompts.STAGE_TWO_SYSTEM`, etc.). Whenever you change a system prompt constant, check `src/mock_backend.py` to keep offline dispatching aligned.
- Because `CachedLLM` hashes `[cache_identity, prompt_json, temperature]`, any prompt edit naturally invalidates stale cached entries on the next run.

## Rebuilding the LaTeX Report

`run_benchmark.py` populates `report/generated/results_rows.tex`, `report/generated/status.tex`, and `report/generated/figures/*.png` whenever it runs with the default `--output artifacts`.

To compile the PDF (requires `latexmk` and IEEEtran):

```bash
cd report
latexmk -pdf finkg_boundary.tex
```

Do not commit LaTeX build artifacts (`*.aux`, `*.log`, `*.out`, `*.bbl`, `*.blg`, `*.fls`, `*.fdb_latexmk`); `.gitignore` already excludes them.

## Code Conventions

- Python 3.11+ syntax and type annotations (`X | Y`, `list[...]`, `dict[...]`).
- Validate structured boundaries with Pydantic v2 (`src/schemas.py`, `src/config.py`).
- Keep functions small and pure where practical so metrics and verification logic remain independently testable.
- Avoid introducing `print()` inside `src/`; route CLI logging through `log()` in `run_benchmark.py`.
