# Contributing to FinKG-Boundary

Thank you for your interest in contributing to FinKG-Boundary.

## Development Setup

1. Ensure Python 3.11 or later is installed.
2. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```
3. Install the package and development dependencies in editable mode:
   ```bash
   pip install -e ".[dev]"
   ```
4. Verify your environment offline:
   ```bash
   pytest
   python run_benchmark.py --mock --limit 30 --output artifacts/local-mock
   ```

## Making Changes

- **Keep changes minimal and focused.** Avoid unrelated refactors inside feature or bug-fix pull requests.
- **Follow existing patterns.** The codebase uses Pydantic v2 schemas (`src/schemas.py`), strict config validation (`src/config.py`), deterministic offline mocks (`src/mock_backend.py`), and DuckDB-backed caching (`src/data/store.py`).
- **Add tests for behavior changes.** Place unit and integration tests under `tests/`. All tests must pass offline using the mock backend and hashing embeddings — never depend on live LLM APIs or network access in tests.
- **Preserve reproducibility markers.** `README.md` contains `<!-- results:start -->` and `<!-- results:end -->` markers updated automatically by `run_benchmark.py` (`src/eval/report_export.py`). Do not remove these markers or hand-edit the generated results table inside them.
- **Do not commit secrets or restricted data.** Never commit `.env` files, API keys, DuckDB cache files (`*.duckdb`), or raw dataset text without checking upstream licensing terms (see [SECURITY.md](SECURITY.md) and [README.md](README.md#data-and-licences)).

## Adding a New Experimental Arm

1. Subclass `ExperimentalArm` in `src/arms/`.
2. Register the class in `src/arms/registry.py` and add its name to `ARM_NAMES` in `src/schemas.py`.
3. Add prompt helpers in `src/prompts.py` and corresponding handling in `src/mock_backend.py` so offline tests and CI continue to work.
4. Add unit tests covering parsing, grounding, and abstention behavior in `tests/`.

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` — new capability, arm, ablation, or evaluation metric
- `fix:` — bug fix in benchmark logic, parsing, or scoring
- `docs:` — documentation, report, or README updates
- `test:` — new or updated tests
- `ci:` — GitHub Actions workflow changes
- `chore:` — tooling, configuration, or repository maintenance

## Pull Request Checklist

- [ ] `pytest` passes offline with no network access required.
- [ ] `python run_benchmark.py --mock --limit 30 --output artifacts/local-mock` exits cleanly.
- [ ] Documentation (`README.md`, `docs/`) is updated if CLI flags, config fields, or schemas changed.
- [ ] No secrets, `.env` files, or `.duckdb` databases are staged.
