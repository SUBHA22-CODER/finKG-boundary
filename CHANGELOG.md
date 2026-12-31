# Changelog

All notable changes to FinKG-Boundary are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Engineering documentation under `docs/` (architecture, setup, API/CLI reference, development guide, deployment, security).
- Repository governance files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `Makefile`).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`), issue templates, and pull request template.

## [0.1.0] - 2026-12-31

### Added
- Five-arm financial sentiment benchmark (`llm_only`, `vector_rag`, `llm_kg_rag`, `scaffold_kg_rag`, `sentic_kg_rag`) orchestrated by `run_benchmark.py`.
- Two-stage verified symbolic scaffolding with SenticNet 9 enrichment (`src/symbolic/sentic_enricher.py`, `src/arms/sentic_kg_rag.py`).
- Entity-masking ablation (`--ablation entity-mask`) hiding NSE/BSE tickers, bare uppercase codes, and seven ambiguous Indian company/index names from SenticNet (`src/eval/ablation.py`).
- Three-turn scripted conversational pressure harness (`src/eval/pressure_harness.py`) computing BFR@k and survival curves.
- Knowledge-boundary dataset builder with entity-mismatch and generic finance distractors plus target-evidence masking (`src/data/distractors.py`, `src/data/loader.py`).
- DuckDB-backed experiment store and SHA-256 LLM response cache (`src/data/store.py`, `src/llm_client.py`).
- Paired bootstrap confidence intervals, exact McNemar tests with Holm correction, and two-model scale contrast (`src/eval/metrics.py`, `src/eval/comparisons.py`).
- Automated figure generation, error-case selection, LaTeX report export, and README results writer (`src/eval/charts.py`, `src/eval/cases.py`, `src/eval/report_export.py`).
- Streamlit trace viewer for inspecting evidence, scaffolds, citations, and pressure dialogues (`app/trace_viewer.py`).
- Offline deterministic mock backend and hashing embedder (`src/mock_backend.py`, `src/retrieval/embeddings.py`).
- Unit and integration test suite under `tests/` (9 test modules).
- Pilot live benchmark artifacts for `gemma-4-31b-it` and `gemma-4-26b-a4b-it` (N = 90, seed 42) and IEEEtran report draft under `report/`.
