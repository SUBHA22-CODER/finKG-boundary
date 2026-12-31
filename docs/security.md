# Security Documentation

This document summarizes the security posture, data-handling rules, and threat boundaries of FinKG-Boundary.

## Secrets Management

- **Environment variables only:** `src/config.py` loads `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` from process environment variables or a local `.env` file via `python-dotenv`.
- **Git exclusion:** `.gitignore` ignores `.env` and `.env.*` while explicitly keeping `.env.example` tracked (`!.env.example`).
- **No key persistence in DuckDB:** `ExperimentStore` saves `ExperimentConfig` (`model_dump()`) in the `runs` table — it does **not** store `LLMSettings` or `LLM_API_KEY`.
- **Secret scanning:** Before pushing changes, verify no credentials are staged using `git diff --cached` and confirm `.env` is ignored via `git check-ignore -v .env`.

## Data and Artifact Handling

- **Third-party text in caches and exports:**
  - `artifacts/finkg.duckdb` stores full prompts, LLM responses, and dataset text from live runs and is gitignored (`*.duckdb`).
  - `artifacts/runs/india_label_audit.csv` and `artifacts/runs/*/cases.json` contain dataset text from `kdave/Indian_Financial_News` and/or Financial PhraseBank, and `artifacts/runs/*/kg_graph.json` holds facts extracted from it. All three are gitignored. Review upstream dataset licensing before sharing them.
- **No PII intended:** The benchmark operates on public financial news datasets and synthetic fictional company statements (`src/data/fixture.json`). Do not feed confidential, proprietary, or regulated personal financial data into external OpenAI-compatible APIs without appropriate agreements.

## Code and Input Safety

- **No `eval` / `exec` / shell execution:** Structured LLM outputs are parsed strictly with `json.JSONDecoder` (`strict=False`) and validated through Pydantic v2 schemas (`src/llm_client.py`, `src/schemas.py`).
- **Parameterized SQL:** Queries in `src/data/store.py` use `?` parameter binding for all runtime values. Table names in `start_run` come exclusively from the hardcoded `RUN_TABLES` tuple.
- **Strict config validation:** `ExperimentConfig` sets `ConfigDict(extra="forbid")` to reject unexpected YAML keys.
- **Bounded JSON recovery:** `extract_json_object` catches `RecursionError` and `ValueError` against deeply nested or malformed model outputs.
- **Prompt injection scope:** Prompts wrap untrusted evidence in XML-style tags (`<evidence>`, `<kg_triples>`, `<scaffold>`), and `verify_scaffold()` drops any concept or triple ID not supplied in the retrieved context. Because LLM outputs are never executed as code, prompt injection can affect classification accuracy or abstention rather than host execution.

## Reporting Vulnerabilities

See [SECURITY.md](../SECURITY.md) for private disclosure instructions.
