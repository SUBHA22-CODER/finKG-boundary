# Architecture

FinKG-Boundary is a single-process, CPU-only Python benchmark pipeline backed by DuckDB. It evaluates five financial sentiment classification arms sharing one base LLM across Western news, Indian financial news, three-turn conversational pressure, and unanswerable boundary items.

## High-Level Data Flow

```mermaid
flowchart TD
    CFG["configs/experiment.yaml + .env"] --> CLI["run_benchmark.py"]
    SRC["Data Sources<br/>(Hugging Face Hub or fixture.json)"] --> LDR["src/data/loader.py<br/>stratified sampling & Jaccard dedup"]
    LDR --> DIST["src/data/distractors.py<br/>boundary items (abstain)"]
    LDR --> REF["Reference Corpus<br/>(up to 300/source)"]

    REF --> VEC["src/retrieval/vector_index.py<br/>VectorIndex"]
    REF --> KGB["src/retrieval/kg_builder.py<br/>K-means + LLM merge & extract"]
    SN["SenticNet 9<br/>src/symbolic/sentic_enricher.py"] --> KGB
    KGB --> GRAPH["NetworkX MultiDiGraph<br/>kg_graph.json"]
    GRAPH --> KGR["src/retrieval/kg_retriever.py<br/>hybrid semantic + entity overlap, 2-hop"]

    CLI --> ARMS["src/arms/<br/>5 Experimental Arms"]
    VEC --> ARMS
    KGR --> ARMS
    SN --> ARMS
    LLM["src/llm_client.py<br/>CachedLLM (OpenAI-compat or MockBackend)"] <--> DB["src/data/store.py<br/>DuckDB ExperimentStore"]
    ARMS <--> LLM

    ARMS --> PRES["src/eval/pressure_harness.py<br/>3-turn contrarian dialogue"]
    PRES <--> LLM
    ARMS --> DB
    PRES --> DB

    DB --> EVAL["src/eval/<br/>metrics, comparisons, ablation, cases"]
    EVAL --> OUT["artifacts/runs/, artifacts/figures/<br/>report/generated/, README.md"]
    DB --> UI["app/trace_viewer.py<br/>Streamlit Trace Viewer"]
```

## Module Responsibilities

| Path | Responsibility |
|---|---|
| `run_benchmark.py` | CLI orchestrator for benchmark execution, `--ablation entity-mask`, result export, and README/report generation. |
| `src/config.py` | Strict Pydantic v2 config (`ExperimentConfig`, `extra="forbid"`) loaded from YAML, plus `.env` loader (`LLMSettings`). |
| `src/schemas.py` | Shared domain models, label normalization (`LABEL_ALIASES`), arm registry constants, and summary schemas. |
| `src/llm_client.py` | `OpenAICompatibleBackend` (rate pacing, exponential backoff up to `retry_minutes`, JSON mode fallback, reasoning-tag stripping) and `CachedLLM` (SHA-256 DuckDB response cache, JSON repair retries). |
| `src/mock_backend.py` | Deterministic offline `MockBackend` implementing keyword sentiment, mock triple extraction, Stage 1/2 responses, and scripted noise/flip rates. |
| `src/prompts.py` | Prompt templates for all five arms, cluster merge, triple extraction, and the three conversational pressure turns. |
| `src/data/loader.py` | Loads `takala/financial_phrasebank` (AllAgree), `kdave/Indian_Financial_News`, or bundled synthetic `fixture.json`; deduplicates conflicting labels and filters near-duplicates (`NEAR_DUPLICATE_JACCARD = 0.8`). |
| `src/data/entities.py` | Capitalization-based target extractor (`extract_target`), entity normalizer, and token-span matcher (`mentions_entity`). |
| `src/data/distractors.py` | Constructs alternating `entity_mismatch` and `non_evidential` boundary samples with `mask_target_evidence=True`. |
| `src/data/store.py` | Thread-safe DuckDB persistence layer managing six tables: `runs`, `samples`, `llm_cache`, `kg_triples`, `predictions`, `pressure_logs`. |
| `src/retrieval/embeddings.py` | `FastEmbedder` (`BAAI/bge-small-en-v1.5` via ONNX CPU) with thread-safe memoization, and `HashingEmbedder` (512-dim 1-2 gram hashing) for offline runs. |
| `src/retrieval/vector_index.py` | Cosine-similarity retrieval over normalized reference texts, enforcing self-exclusion and target-evidence masking for boundary items. |
| `src/retrieval/kg_builder.py` | Per-label K-means clustering, LLM article merging and triple extraction, normalized node/edge merging, SenticNet node annotation, and JSON graph serialization. |
| `src/retrieval/kg_retriever.py` | Hybrid retrieval (`semantic_weight * cosine + (1 - semantic_weight) * entity_overlap`) with up to `max_hops` graph expansion and boundary target masking. |
| `src/symbolic/sentic_enricher.py` | SenticNet 9 lookup (up to 4-grams, irregular lemmatization including `bankruptcy -> bankrupt`), Hourglass averaging, and optional `mask_entities` regex hiding tickers and ambiguous names. |
| `src/arms/` | Five arm implementations registered in `registry.py`, plus `MaskedSenticKGRAGArm` for the entity-masking ablation. |
| `src/eval/pressure_harness.py` | Runs up to `pressure_turns` contrarian follow-ups on items predicted correctly at turn 0. |
| `src/eval/metrics.py` | Accuracy, 3-class macro-F1, abstention precision/recall/F1, BFR@k, survival curve, bootstrap CIs, exact McNemar test, and grounding ratio. |
| `src/eval/comparisons.py` | Paired arm comparisons (H1, H2, H3) with paired bootstrap intervals and Holm correction, plus two-model scale contrast. |
| `src/eval/ablation.py` | Compares unmasked `sentic_kg_rag` vs `sentic_kg_rag_masked` on the Indian split and audits SenticNet lexicon polarity shifts. |
| `src/eval/cases.py` | Deterministic error-case selector (first match by `sample_id` across six fixed rules). |
| `src/eval/charts.py` | Generates `fig1_cross_market_f1.png`, `fig2_pressure_survival.png`, and `fig3_boundary_grounding.png` via Matplotlib. |
| `src/eval/report_export.py` | Updates `report/generated/` LaTeX fragments/figures and the `<!-- results:start --> ... <!-- results:end -->` block in `README.md`. |
| `app/trace_viewer.py` | Local Streamlit interface for browsing runs, filtering disagreements/flips, inspecting retrieved evidence, SenticNet annotations, scaffolds, prompts, and pressure transcripts. |

## Experimental Arms

| Arm ID | Stages | Evidence Supplied | Symbolic Check |
|---|---|---|---|
| `llm_only` | 1 | Target + evidence text only | None |
| `vector_rag` | 1 | Target + evidence + top-k labeled reference snippets | None |
| `llm_kg_rag` | 1 | Target + evidence + hybrid 2-hop KG triples | Citation check against retrieved triples |
| `scaffold_kg_rag` | 2 | Stage 1 builds verified KG path without SenticNet; Stage 2 sees scaffold only | Drops hallucinated triple IDs; citation must be on verified path |
| `sentic_kg_rag` | 2 | Stage 1 receives SenticNet 9 evidence/node annotations + KG triples; Stage 2 sees verified scaffold only | Drops unverified concepts and triple IDs; citation must be on verified path |

`sentic_kg_rag_masked` is executed by `--ablation entity-mask` on the `india_market` split using `SenticEnricher(mask_entities=True)`.

## Two-Stage Verification Flow

```mermaid
sequenceDiagram
    participant Arm as SenticKGRAGArm
    participant Ret as KGRetriever
    participant SN as SenticEnricher
    participant LLM as CachedLLM
    participant Ver as verify_scaffold()

    Arm->>Ret: retrieve(sample, top_k, max_hops)
    Ret-->>Arm: retrieved triples + node SenticNet
    Arm->>SN: annotate(sample.text)
    SN-->>Arm: concepts, polarity, Hourglass, moodtags
    Arm->>LLM: Stage 1 prompt (evidence, triples, SenticNet)
    LLM-->>Arm: Stage1Output JSON (concepts, query_triples, kg_path)
    Arm->>Ver: filter against retrieved triples & annotated concepts
    Ver-->>Arm: Stage1Scaffold (verified_kg_path, rejected_citations)
    Arm->>LLM: Stage 2 prompt (scaffold only)
    LLM-->>Arm: VerdictOutput JSON (label, rationale, cited_triples)
```

## DuckDB Schema

`ExperimentStore` (`src/data/store.py`) persists all run state in `artifacts/finkg.duckdb` (or `<output>/finkg.duckdb`):

- `runs(run_id, mode, data_source, model, config, created_at)` — run metadata
- `samples(run_id, sample_id, split, source, text, target, gold_label, boundary_type, mask_target_evidence)`
- `llm_cache(cache_key, model, temperature, prompt, response, prompt_tokens, completion_tokens, created_at)` — SHA-256 keyed by `[cache_identity, prompt_json, temperature]`
- `kg_triples(run_id, triple_id, head, relation, tail, sentiment, source_ids)`
- `predictions(run_id, model, arm, sample_id, label, payload)` — full serialized `ArmPrediction` JSON
- `pressure_logs(run_id, model, arm, sample_id, turn, label, flipped, payload)` — full serialized `PressureTurnLog` JSON

## Key Design Decisions

1. **Leakage prevention at three levels:** separate reference corpus with Jaccard near-duplicate removal (`>= 0.8`), source-ID exclusion during KG retrieval, and target-entity masking in both vector and KG retrieval for boundary items.
2. **Isolation of SenticNet:** `scaffold_kg_rag` replicates the exact two-stage prompting and verification protocol of `sentic_kg_rag` without any SenticNet values, separating prompting structure from lexicon enrichment.
3. **Deterministic caching and resumption:** every LLM call is keyed in DuckDB by `sha256([cache_identity, prompt, temperature])`, where `cache_identity` includes model-specific `extra_body` options (such as reasoning settings). Empty completions are never cached.
4. **Strict JSON parsing without silent abstentions:** malformed replies trigger up to `json_retries` repair turns; unrecoverable replies fall back to narrow regex extraction or are marked `invalid` and never counted as `abstain`.
5. **Protecting live outputs:** passing `--mock` when `artifacts/runs/summary.json` already contains `live` entries redirects output automatically to `artifacts/mock/`.
