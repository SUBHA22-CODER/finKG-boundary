# Setup Guide

## Prerequisites

- Python **3.11 or later** (CPU only; no GPU required)
- Internet access only for installing packages, live Hugging Face dataset/model downloads, and live LLM API calls
- Optional: LaTeX (`latexmk`) to rebuild `report/finkg_boundary.pdf`

## 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/SUBHA22-CODER/finKG-boundary.git
cd finKG-boundary
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Windows (cmd):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

> **Windows note:** If `python` launches the Microsoft Store stub, invoke your installed Python binary explicitly (or `py -3 -m venv .venv`).

## 2. Install Dependencies

```bash
pip install -e ".[dev]"
```

This installs the package in editable mode together with `pytest` and all runtime dependencies declared in `pyproject.toml` (including `duckdb`, `networkx`, `pydantic`, `openai`, `sentic`, `fastembed`, `datasets`, `huggingface-hub`, `scikit-learn`, `numpy`, `matplotlib`, `streamlit`, `pyyaml`, and `python-dotenv`).

## 3. Verify Offline Setup

Run the test suite and a 30-item mock benchmark (uses `src/data/fixture.json`, `HashingEmbedder`, and `MockBackend` — no network or API key required):

```bash
pytest
python run_benchmark.py --mock --limit 30 --output artifacts/local-mock
```

Output artifacts are written under `artifacts/local-mock/`. If you omit `--output` when live results already exist in `artifacts/runs/summary.json`, mock runs automatically redirect to `artifacts/mock/` so live results are not overwritten.

## 4. Configure Live LLM Access

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Fill in the three required variables:

| Variable | Description | Example |
|---|---|---|
| `LLM_BASE_URL` | OpenAI-compatible API base URL | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `LLM_API_KEY` | Provider API key (keep secret; `.env` is gitignored) | *(your key)* |
| `LLM_MODEL` | One or more comma-separated model IDs | `gemma-4-31b-it,gemma-4-26b-a4b-it` |

Any OpenAI-compatible provider works (for example, Google AI Studio or OpenRouter). Provider-specific request options (such as disabling reasoning tokens) live under `model_options` in `configs/experiment.yaml`.

## 5. Run a Live Benchmark

Start with a small sample to verify credentials, rate limits, and Hugging Face downloads:

```bash
python run_benchmark.py --seed 42 --limit 30
```

Run the full design (300 items per model):

```bash
python run_benchmark.py --seed 42
```

Run the entity-masking ablation after a finished run for the same seed and sample size:

```bash
python run_benchmark.py --seed 42 --limit 90 --ablation entity-mask
```

Interrupting a run is safe: completed LLM responses are persisted in `<output>/finkg.duckdb` (`llm_cache` table) and reused automatically on rerun.

## 6. Inspect Results in the Trace Viewer

```bash
streamlit run app/trace_viewer.py
```

Open `http://localhost:8501` in a browser. The sidebar lets you select `artifacts/finkg.duckdb` or `artifacts/mock/finkg.duckdb`, model, run, split, and error filter.

> **Note:** `artifacts/finkg.duckdb` is excluded from Git because it caches dataset text from live runs. To populate the viewer locally without an API key, run `python run_benchmark.py --mock --limit 30` (it writes to `artifacts/mock/finkg.duckdb` when live summaries exist).

## Troubleshooting

- **`Missing LLM_API_KEY` error:** Confirm `.env` exists at the repository root (not inside `src/`) or pass `--mock` for offline checks.
- **DuckDB `IOException` in Streamlit:** Only one process can hold a DuckDB write lock. Wait for a running `run_benchmark.py` process to exit, then reload the browser tab.
- **Rate limit errors (`429`):** Lower `requests_per_minute` in `configs/experiment.yaml`. Transient errors back off automatically up to `retry_minutes`; daily quota errors (`PerDay`) fail fast.
- **Slow first live run:** The first live invocation downloads `takala/financial_phrasebank`, `kdave/Indian_Financial_News`, and `BAAI/bge-small-en-v1.5` from Hugging Face into the local cache.
