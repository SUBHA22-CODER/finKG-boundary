# Security Policy

## Supported Versions

FinKG-Boundary is an active research benchmark currently at `0.1.0`. Security fixes are applied to the `main` branch.

| Version | Supported |
|---|---|
| `main` (`0.1.0`) | Yes |

## Reporting a Vulnerability

If you discover a security vulnerability (for example, unintended secret logging, unsafe deserialization, path traversal, or prompt/artifact leakage), please **do not** open a public issue.

Instead, report it privately via GitHub Security Advisories for `SUBHA22-CODER/finKG-boundary`:
<https://github.com/SUBHA22-CODER/finKG-boundary/security/advisories/new>

Include:
1. A clear description of the issue and affected file(s).
2. Steps to reproduce or a minimal proof of concept.
3. Any potential impact (e.g., credential exposure, data leakage, arbitrary file write).

## Security Considerations for Users

- **API credentials:** Store `LLM_API_KEY` only in a local `.env` file (excluded by `.gitignore`) or environment variables. Never pass keys directly on shared command lines or commit them.
- **DuckDB caches:** `artifacts/finkg.duckdb` caches full prompts, model responses, and dataset text from live runs. It is gitignored and should not be committed or served publicly without verifying dataset licensing and reviewing contents.
- **Trace viewer:** `app/trace_viewer.py` is intended for local inspection (`localhost:8501`). Do not expose it directly to the public internet without authentication and network controls.
- **Third-party datasets and lexicons:** Financial PhraseBank (CC BY-NC-SA 3.0), SenticNet 9 (non-commercial use), and `kdave/Indian_Financial_News` (no stated license) carry separate usage restrictions outside the repository's MIT code license.

For additional details, see [docs/security.md](docs/security.md).
