## Summary

Describe what changed and why.

## Scope

- [ ] Bug fix
- [ ] New feature / arm / ablation
- [ ] Documentation / report
- [ ] Tests / CI / tooling

## Verification

- [ ] `python -m compileall -q src app tests run_benchmark.py` passes
- [ ] `pytest` passes offline (paste summary below)
- [ ] `python run_benchmark.py --mock --limit 30 --output artifacts/local-mock` exits with code 0

## Safety and Reproducibility Checklist

- [ ] No secrets, `.env` files, or API keys included
- [ ] No `.duckdb` caches or unintended temporary artifacts staged
- [ ] `<!-- results:start -->` and `<!-- results:end -->` markers in `README.md` preserved
- [ ] Relevant documentation updated (`README.md`, `docs/`, `CHANGELOG.md`)
