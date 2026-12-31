# Deployment Guide

FinKG-Boundary is a research benchmark CLI plus a local Streamlit trace viewer (`app/trace_viewer.py`). It does not require a cloud backend or persistent database server.

## Local Execution (Recommended)

Run the Streamlit viewer against your local DuckDB cache:

```bash
streamlit run app/trace_viewer.py --server.port 8501
```

Bind explicitly to localhost if running on a shared network:

```bash
streamlit run app/trace_viewer.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

## Operational Notes

- **Database locking:** DuckDB permits one writer or multiple readers, not concurrent write + read from separate processes. `app/trace_viewer.py` opens databases with `read_only=True` and catches `duckdb.IOException`, showing a reload warning while `run_benchmark.py` is actively writing.
- **Populating the viewer in a fresh clone:** `artifacts/finkg.duckdb` is gitignored. Run `python run_benchmark.py --mock --limit 30` to generate `artifacts/mock/finkg.duckdb` for offline exploration, or run a live benchmark to populate `artifacts/finkg.duckdb`.
- **Resuming long live runs:** Run `run_benchmark.py` inside a persistent shell/terminal (`tmux`, `screen`, or a scheduled runner). Every completed API call is stored in `llm_cache`, so restarting the exact same command resumes without paying for completed calls.
- **No public unauthenticated hosting for live caches:** Before hosting the trace viewer publicly (for example, on Streamlit Community Cloud or behind a reverse proxy), verify:
  1. Licensing terms for every dataset stored in the DuckDB file (`takala/financial_phrasebank` is CC BY-NC-SA 3.0; SenticNet 9 is non-commercial; `kdave/Indian_Financial_News` states no license).
  2. Authentication/access controls so prompts, logs, or cached outputs are not exposed publicly.
  3. That no `.env` file or `LLM_API_KEY` is present in the deployed container or image.

## CI / Automated Execution

`.github/workflows/ci.yml` runs on pushes and pull requests to `main`:
1. Installs the package with `pip install -e ".[dev]"`.
2. Byte-compiles `src/`, `app/`, `tests/`, and `run_benchmark.py`.
3. Runs `pytest` completely offline.
4. Runs `python run_benchmark.py --mock --limit 30 --output "${{ runner.temp }}/finkg-ci-mock"` to validate the end-to-end CLI, export, and chart-rendering path without modifying tracked files.
