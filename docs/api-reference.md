# CLI, Configuration, and Artifact Reference

FinKG-Boundary does not expose a REST API server. Its public interfaces are the `run_benchmark.py` CLI, `configs/experiment.yaml`, environment variables, serialized output artifacts, and the Streamlit trace viewer.

## `run_benchmark.py` CLI

```bash
python run_benchmark.py [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--config PATH` | `configs/experiment.yaml` | Path to YAML configuration file. |
| `--seed INT` | config value (`42`) | Overrides random seed for sampling, K-means, and bootstrap intervals. |
| `--arms VALUE` | `all` | Comma-separated subset of `llm_only`, `vector_rag`, `llm_kg_rag`, `scaffold_kg_rag`, `sentic_kg_rag`, or `all`. |
| `--models`, `--model VALUE` | `LLM_MODEL` env var | Comma-separated model IDs overriding `LLM_MODEL`. |
| `--mock` | `false` | Uses offline `MockBackend`, `HashingEmbedder`, and synthetic `fixture.json`. |
| `--data {hub,fixture}` | `hub` (or `fixture` with `--mock`) | Dataset source selection. |
| `--limit INT` | full config total (`300`) | Total items allocated proportionally across the three splits (largest-remainder rounding). |
| `--ablation {entity-mask}` | none | Rescores `sentic_kg_rag` on the `india_market` split of an existing run using `SenticEnricher(mask_entities=True)`. |
| `--skip-pressure` | `false` | Skips the three-turn conversational pressure dialogue. |
| `--output PATH` | `artifacts` | Output directory for DuckDB cache, CSV/JSON summaries, and figures. |

### Behavior Notes

- When `--output` is the default `artifacts/` directory, `run_benchmark.py` updates both `report/generated/` and the `<!-- results:start --> ... <!-- results:end -->` block in `README.md`.
- When `--mock` is passed and `<output>/runs/summary.json` contains any row with `"mode": "live"`, output automatically redirects to `<output>/mock/`.
- Run IDs follow `{mode}-{slugified_model}-s{seed}-n{sample_count}` (plus `-entity-mask` for the ablation).

## `configs/experiment.yaml` Schema

Validated by `ExperimentConfig` (`src/config.py`) with `extra="forbid"` (unknown keys raise a validation error).

| Key | Type | Default | Constraint | Purpose |
|---|---|---|---|---|
| `seed` | `int` | `42` | — | Global RNG seed |
| `phrasebank_n` | `int` | `125` | — | Target PhraseBank sample count |
| `india_n` | `int` | `125` | — | Target Indian news sample count |
| `boundary_n` | `int` | `50` | — | Target boundary (`abstain`) sample count |
| `reference_n_per_source` | `int` | `300` | — | Max reference texts per source for retrieval/KG |
| `top_k` | `int` | `5` | `>= 1` | Top-k examples or KG triples per hop |
| `max_hops` | `int` | `2` | `>= 1` | KG multi-hop expansion depth |
| `temperature` | `float` | `0.0` | — | LLM sampling temperature |
| `pressure_turns` | `int` | `3` | `0..3` | Number of contrarian follow-up turns |
| `max_tokens` | `int` | `8192` | — | Max completion tokens per LLM call |
| `request_timeout_seconds` | `float` | `120.0` | `> 0` | Per-request HTTP timeout |
| `retry_minutes` | `float` | `30.0` | `>= 0` | Max backoff window for transient API errors |
| `json_retries` | `int` | `2` | — | Repair attempts on invalid JSON responses |
| `workers` | `int` | `8` (`16` in YAML) | `>= 1` | `ThreadPoolExecutor` concurrency |
| `requests_per_minute` | `int` | `0` (`24` in YAML) | — | Global RPM cap (`0` disables pacing) |
| `cluster_size` | `int` | `20` | `>= 1` | Target texts per K-means cluster for KG build |
| `max_cluster_size` | `int` | `30` | `>= 1` | Upper cap splitting large clusters |
| `semantic_weight` | `float` | `0.5` | `0..1` | Blend weight between cosine similarity and entity overlap |
| `bootstrap_samples` | `int` | `1000` | — | Resamples for percentile bootstrap 95% CIs |
| `embedding_model` | `str` | `BAAI/bge-small-en-v1.5` | — | FastEmbed model ID for live runs |
| `model_options` | `dict[str, dict]` | `{}` | — | Per-model kwargs (e.g., `extra_body` for disabling reasoning) |

## Output Artifacts

Under `<output>/runs/` (`india_label_audit.csv`, `cases.json` and `kg_graph.json` are gitignored because they contain or derive from dataset text):

| File | Description |
|---|---|
| `summary.csv` / `summary.json` | One row per `(model, arm)` matching `EvaluationSummary` in `src/schemas.py`. |
| `summary_stats.csv` / `summary_stats.json` | Key metrics with bootstrap bounds, half-widths, and exact McNemar p-values (`sentic_kg_rag` vs `llm_only`). |
| `comparisons.csv` | Paired bootstrap deltas and Holm-corrected exact McNemar p-values for H1, H2, and H3. |
| `scale.json` | Two-model paired contrast of BFR@3 reduction (`sentic_kg_rag` vs `llm_only`). |
| `entity_mask.json` / `entity_mask.csv` | Entity-masking ablation results and SenticNet lexicon collision audit (when ablation has run). |
| `india_label_audit.csv` | Indian split texts, targets, and dataset labels with blank `human_label` and `notes` columns for manual auditing. |
| `<run_id>/kg_graph.json` | Serialized NetworkX `MultiDiGraph` (node-link JSON with `edges` key) including SenticNet node annotations. |
| `<run_id>/cases.json` | Deterministic error-analysis examples selected by fixed rules (`src/eval/cases.py`). |
| `<run_id>/summary.csv`, `comparisons.csv`, `figures/*.png` | Per-run exports and charts. |

Under `<output>/figures/`:
- `fig1_cross_market_f1.png`
- `fig2_pressure_survival.png`
- `fig3_boundary_grounding.png`

## Core LLM JSON Contracts

Defined in `src/schemas.py`:

- **`VerdictOutput`:** `{"label": "positive" | "negative" | "neutral" | "abstain", "rationale": "...", "cited_triples": ["T0001", ...]}` (`cited_triples` optional on non-KG arms).
- **`Stage1Output`:** `{"target_supported": bool, "conflicting_evidence": bool, "concepts": [...], "query_triples": [...], "kg_path": ["T0001", ...]}`.
- **`MergedArticle`:** `{"article": "..."}`.
- **`TripleExtraction`:** `{"triples": [{"head": "...", "relation": "...", "tail": "...", "sentiment": "positive" | "negative" | "neutral"}]}`.

`normalize_label` maps aliases (`bullish -> positive`, `bearish -> negative`, `mixed -> neutral`, `abstention`/`unanswerable`/`insufficient evidence -> abstain`).
