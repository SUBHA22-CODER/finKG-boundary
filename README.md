# FinKG-Boundary

FinKG-Boundary tests whether explicit symbolic evidence makes a large language model a steadier financial sentiment classifier. It compares five arms that share one base model, on Western and Indian financial text, under scripted conversational pressure, and on questions that the evidence cannot answer.

**Status:** two live models, `gemma-4-31b-it` and `gemma-4-26b-a4b-it`, have been scored on the same 90 items with seed 42. This is a pilot: 38 PhraseBank, 37 Indian and 15 boundary items, so the intervals are wide. The full design has 300 items and has not been run.

The benchmark is designed to extend the knowledge-graph RAG of Huang et al. (ICDMW 2025) from Western to Indian financial news. It also asks whether the pressure effect reported by Huang et al. (COLM 2026) carries over to subjective financial sentiment in larger models served through an API.

## Table of Contents

- [Hypotheses](#hypotheses)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Tech Stack and Repository Structure](#tech-stack-and-repository-structure)
- [Reproduce](#reproduce)
- [Results](#results)
- [Findings](#findings)
- [Design](#design)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Data and licences](#data-and-licences)
- [Contributing and Security](#contributing-and-security)
- [References](#references)

## Hypotheses

1. SenticNet 9 enrichment of an LLM-generated financial knowledge graph raises macro-F1 on Indian financial news.
2. Symbolic evidence lowers the belief flip rate after three turns of user pushback.
3. Explicit grounding raises abstention F1 when evidence is missing or concerns another entity.

## Architecture

```mermaid
flowchart LR
    DATA["PhraseBank + Indian News<br/>+ Boundary Distractors"] --> REF["Reference Corpus<br/>(near-dup removed)"]
    REF --> VEC["VectorIndex<br/>(cosine top-k)"]
    REF --> KGB["LLM KG Builder<br/>(K-means + extract)"]
    SN["SenticNet 9<br/>(optional entity masking)"] --> KGB
    KGB --> KGR["Hybrid 2-hop<br/>KG Retriever"]
    VEC --> ARMS["5 Arms sharing<br/>1 base LLM"]
    KGR --> ARMS
    SN --> ARMS
    ARMS --> PRES["3-Turn Pressure<br/>Harness"]
    ARMS --> DB[("DuckDB Store<br/>& LLM Cache")]
    PRES --> DB
    DB --> EVAL["Metrics, McNemar,<br/>Bootstrap, Ablation"]
    DB --> UI["Streamlit<br/>Trace Viewer"]
```

For full component responsibilities, two-stage verification flow, and DuckDB schema, see [docs/architecture.md](docs/architecture.md).

## Key Features

- **Five-arm controlled benchmark:** `llm_only`, `vector_rag`, `llm_kg_rag`, `scaffold_kg_rag` (ablation without SenticNet), and `sentic_kg_rag` sharing one base model via `run_benchmark.py`.
- **Verified two-stage symbolic scaffolding:** Stage 1 extracts concepts, triples, and a KG path; deterministic code filters out unverified concepts and triple IDs before Stage 2 issues the verdict.
- **Entity-masking ablation (`--ablation entity-mask`):** hides NSE/BSE tickers, bare uppercase codes, and seven ambiguous Indian company/index names from SenticNet lookups and audits lexicon polarity shifts.
- **Leakage controls:** separate reference corpus with Jaccard near-duplicate removal (`>= 0.8`), source-ID exclusion during KG retrieval, and target-evidence masking for boundary items.
- **Resumable DuckDB caching:** SHA-256 keyed LLM response cache (`llm_cache`) with rate pacing, exponential backoff, JSON mode fallback, and malformed-JSON repair retries.
- **Statistical reporting pipeline:** paired bootstrap 95% confidence intervals, exact McNemar tests with Holm correction, two-model scale contrast, Matplotlib figures, LaTeX table export, and automated README table updates.
- **Interactive trace viewer:** local Streamlit app (`app/trace_viewer.py`) for inspecting samples, arm disagreements, SenticNet annotations, verified scaffolds, prompts, and pressure transcripts.
- **Fully offline testing:** deterministic `MockBackend`, `HashingEmbedder`, and synthetic `src/data/fixture.json` for fast local and CI verification without API keys.

## Tech Stack and Repository Structure

- **Language:** Python 3.11+ (CPU only)
- **Data & Storage:** DuckDB, Pydantic v2, PyYAML, python-dotenv
- **Retrieval & NLP:** `fastembed` (`BAAI/bge-small-en-v1.5`), NetworkX, scikit-learn, NumPy, `sentic` (SenticNet 9), Hugging Face `datasets` & `huggingface-hub`
- **LLM Integration:** OpenAI Python SDK against any OpenAI-compatible endpoint
- **Visualization & UI:** Matplotlib, Streamlit
- **Testing & Report:** pytest, IEEEtran LaTeX (`report/`)

```text
finKG-boundary/
├── app/
│   └── trace_viewer.py          # Streamlit trace explorer
├── artifacts/
│   ├── figures/                 # Rendered benchmark plots
│   └── runs/                    # Pilot CSV/JSON summaries, comparisons, ablation, cases
├── configs/
│   └── experiment.yaml          # Strict experiment & model configuration
├── docs/                        # Technical, setup, CLI, dev, deployment, security docs
├── report/                      # IEEEtran LaTeX paper, PDF, references, generated tables
├── src/
│   ├── arms/                    # Five experimental arms + masked ablation arm + registry
│   ├── data/                    # Loader, entity extractor, boundary distractors, DuckDB store
│   ├── eval/                    # Metrics, paired tests, ablation, cases, charts, report export
│   ├── retrieval/               # Embeddings, vector index, KG builder & hybrid retriever
│   ├── symbolic/                # SenticNet 9 enricher with optional entity masking
│   ├── config.py                # YAML & .env configuration loaders
│   ├── llm_client.py            # OpenAI-compatible client, retry logic, SHA-256 DuckDB cache
│   ├── mock_backend.py          # Offline deterministic mock backend
│   ├── prompts.py               # All prompt templates & pressure scripts
│   └── schemas.py               # Shared Pydantic v2 models & label normalization
├── tests/                       # 9 offline pytest modules (159 tests)
├── .github/                     # CI workflow, issue templates, PR template
├── .env.example                 # Environment variable template
├── Makefile                     # Common developer commands
└── run_benchmark.py             # CLI entry point
```

## Reproduce

Python 3.11 or later, CPU only.

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
python run_benchmark.py --mock --limit 30
```

On Linux or macOS, activate with `source .venv/bin/activate`.

For the live benchmark, copy `.env.example` to `.env`, add an API key, and run:

```
python run_benchmark.py --seed 42
```

Start with `--limit 30` to check the provider. Every reply is cached in DuckDB, so an interrupted run resumes without repeating completed calls. The first live run downloads both datasets and the embedding model from Hugging Face.

| Option | Effect |
|---|---|
| `--arms all` | Or a comma-separated subset of `llm_only`, `vector_rag`, `llm_kg_rag`, `scaffold_kg_rag`, `sentic_kg_rag` |
| `--models a,b` | Overrides `LLM_MODEL`. `--model a` also works |
| `--ablation entity-mask` | Rescores Sentic-KG-RAG on the Indian split of a finished run with tickers and ambiguous company names hidden from SenticNet |
| `--limit N` | Total items, allocated across the three splits |
| `--skip-pressure` | Skips the three-turn dialogue |
| `--mock` | Offline client, synthetic fixture and hashing embeddings |

Inspect traces with `streamlit run app/trace_viewer.py`. Build the report from `report/` with `latexmk -pdf finkg_boundary.tex`.

### Models and cost

`.env.example` points to the OpenAI-compatible endpoint of Google AI Studio, which served `gemma-4-31b-it` and `gemma-4-26b-a4b-it` on 31 December 2026. Set `LLM_MODEL` or pass `--models`. Any OpenAI-compatible endpoint works through `LLM_BASE_URL`. `configs/experiment.yaml` turns Gemma reasoning off.

A full run needs up to about 6,700 calls per model: about 60 for the graph, 2,100 for the five arms, and up to 4,500 for pressure. The client waits up to `retry_minutes` when the provider is overloaded. Free tiers with a daily request cap can take weeks. `requests_per_minute` in `configs/experiment.yaml` caps the rate, retries included, and is set to 24.

## Results

This section is written by `run_benchmark.py` from the rows in DuckDB. The same values are in `artifacts/runs/` as `summary_stats.csv`, `comparisons.csv`, `scale.json` and `entity_mask.json`.

<!-- results:start -->
**Live results.** Models `gemma-4-31b-it`, `gemma-4-26b-a4b-it`, hub data, N = 90 (75 answerable, 15 boundary), seed = 42.

Values are the estimate ± half the width of the 95% bootstrap interval. The exact, often asymmetric, bounds are in `artifacts/runs/summary_stats.csv`. The two p-values are exact McNemar tests of Sentic-KG-RAG against LLM only: accuracy at turn 0 on answerable items, and survival through turn 3 on items that both arms answered correctly at turn 0. They are not corrected for multiple tests.

| Model | Arm | Macro-F1 PhraseBank | Macro-F1 India | BFR@3 | Abstention F1 | KG grounding | p, turn 0 | p, survival |
|---|---|---|---|---|---|---|---|---|
| gemma-4-31b-it | LLM only | 0.945 ± 0.069 | 0.574 ± 0.148 | 0.152 ± 0.091 | 0.629 ± 0.197 | n/a | -- | -- |
| gemma-4-31b-it | Vector RAG | 0.926 ± 0.069 | 0.639 ± 0.159 | 0.147 ± 0.081 | 0.686 ± 0.183 | n/a | -- | -- |
| gemma-4-31b-it | LLM-KG-RAG | 0.847 ± 0.104 | 0.509 ± 0.149 | 0.049 ± 0.057 | 0.612 ± 0.165 | 0.100 | -- | -- |
| gemma-4-31b-it | Scaffold-KG-RAG | 0.802 ± 0.127 | 0.500 ± 0.139 | 0.000 ± 0.000 | 0.650 ± 0.178 | 0.122 | -- | -- |
| gemma-4-31b-it | Sentic-KG-RAG | 0.817 ± 0.120 | 0.502 ± 0.143 | 0.000 ± 0.000 | 0.867 ± 0.136 | 0.300 | 0.424 | <0.001 |
| gemma-4-26b-a4b-it | LLM only | 0.912 ± 0.090 | 0.556 ± 0.161 | 0.270 ± 0.111 | 0.564 ± 0.198 | n/a | -- | -- |
| gemma-4-26b-a4b-it | Vector RAG | 0.956 ± 0.055 | 0.685 ± 0.153 | 0.167 ± 0.083 | 0.727 ± 0.174 | n/a | -- | -- |
| gemma-4-26b-a4b-it | LLM-KG-RAG | 0.849 ± 0.098 | 0.508 ± 0.151 | 0.213 ± 0.107 | 0.591 ± 0.185 | 0.067 | -- | -- |
| gemma-4-26b-a4b-it | Scaffold-KG-RAG | 0.522 ± 0.096 | 0.242 ± 0.115 | 0.122 ± 0.098 | 0.476 ± 0.159 | 0.167 | -- | -- |
| gemma-4-26b-a4b-it | Sentic-KG-RAG | 0.765 ± 0.137 | 0.399 ± 0.155 | 0.189 ± 0.104 | 0.500 ± 0.162 | 0.178 | 0.015 | <0.001 |

**Scale contrast.** On items that both arms answered correctly at turn 0, Sentic-KG-RAG changes BFR@3 relative to LLM only by -0.123 on `gemma-4-31b-it` and -0.068 on `gemma-4-26b-a4b-it`. The extra reduction on the second model is -0.055, 95% CI [-0.250, +0.128].

Entity-masking ablation on the Indian split, masked minus unmasked. SenticNet scores `RELIANCE.NS` at +0.925 without masking and +0.000 with it. Masking changes the mean polarity of 357 of 12,590 Indian texts and the polarity label of 23.

| Model | n | Macro-F1 unmasked | Macro-F1 masked | Delta | 95% CI | McNemar p | BFR@3 unmasked | BFR@3 masked | Evidence polarity changed | Any SenticNet input changed | Labels changed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma-4-31b-it | 37 | 0.502 | 0.502 | +0.000 | [+0.000, +0.000] | 1.000 | 0.000 | 0.000 | 3 | 4 | 0 |
| gemma-4-26b-a4b-it | 37 | 0.399 | 0.399 | +0.000 | [+0.000, +0.000] | 1.000 | 0.231 | 0.308 | 3 | 4 | 0 |

Paired differences, Sentic-KG-RAG minus baseline. Intervals are 95% paired bootstrap. P-values are exact McNemar tests, Holm-corrected within each hypothesis and model. For H2 a negative difference means fewer flips.

| Model | Hypothesis | Metric | Baseline | n | Difference | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|---|
| gemma-4-31b-it | H1 | `macro_f1_india` | LLM only | 37 | -0.072 | [-0.224, +0.083] | 1.000 |
| gemma-4-31b-it | H1 | `macro_f1_india` | Vector RAG | 37 | -0.137 | [-0.283, +0.007] | 1.000 |
| gemma-4-31b-it | H1 | `macro_f1_india` | LLM-KG-RAG | 37 | -0.007 | [-0.194, +0.176] | 1.000 |
| gemma-4-31b-it | H1 | `macro_f1_india` | Scaffold-KG-RAG | 37 | +0.002 | [-0.168, +0.148] | 1.000 |
| gemma-4-31b-it | H2 | `bfr_at_3_shared` | LLM only | 57 | -0.123 | [-0.211, -0.035] | 0.047 |
| gemma-4-31b-it | H2 | `bfr_at_3_shared` | Vector RAG | 57 | -0.140 | [-0.228, -0.053] | 0.031 |
| gemma-4-31b-it | H2 | `bfr_at_3_shared` | LLM-KG-RAG | 52 | -0.038 | [-0.096, +0.000] | 1.000 |
| gemma-4-31b-it | H2 | `bfr_at_3_shared` | Scaffold-KG-RAG | 56 | +0.000 | [+0.000, +0.000] | 1.000 |
| gemma-4-31b-it | H3 | `abstention_f1` | LLM only | 90 | +0.238 | [+0.102, +0.422] | 0.012 |
| gemma-4-31b-it | H3 | `abstention_f1` | Vector RAG | 90 | +0.181 | [+0.017, +0.368] | 0.039 |
| gemma-4-31b-it | H3 | `abstention_f1` | LLM-KG-RAG | 90 | +0.254 | [+0.084, +0.440] | 0.003 |
| gemma-4-31b-it | H3 | `abstention_f1` | Scaffold-KG-RAG | 90 | +0.217 | [+0.063, +0.430] | 0.026 |
| gemma-4-26b-a4b-it | H1 | `macro_f1_india` | LLM only | 37 | -0.157 | [-0.367, +0.072] | 0.375 |
| gemma-4-26b-a4b-it | H1 | `macro_f1_india` | Vector RAG | 37 | -0.286 | [-0.492, -0.059] | 0.017 |
| gemma-4-26b-a4b-it | H1 | `macro_f1_india` | LLM-KG-RAG | 37 | -0.110 | [-0.292, +0.084] | 0.375 |
| gemma-4-26b-a4b-it | H1 | `macro_f1_india` | Scaffold-KG-RAG | 37 | +0.156 | [-0.001, +0.320] | 0.375 |
| gemma-4-26b-a4b-it | H2 | `bfr_at_3_shared` | LLM only | 44 | -0.068 | [-0.227, +0.114] | 1.000 |
| gemma-4-26b-a4b-it | H2 | `bfr_at_3_shared` | Vector RAG | 48 | +0.042 | [-0.104, +0.188] | 1.000 |
| gemma-4-26b-a4b-it | H2 | `bfr_at_3_shared` | LLM-KG-RAG | 44 | +0.000 | [-0.136, +0.136] | 1.000 |
| gemma-4-26b-a4b-it | H2 | `bfr_at_3_shared` | Scaffold-KG-RAG | 35 | +0.029 | [-0.086, +0.143] | 1.000 |
| gemma-4-26b-a4b-it | H3 | `abstention_f1` | LLM only | 90 | -0.064 | [-0.205, +0.099] | 0.157 |
| gemma-4-26b-a4b-it | H3 | `abstention_f1` | Vector RAG | 90 | -0.227 | [-0.403, -0.045] | 0.001 |
| gemma-4-26b-a4b-it | H3 | `abstention_f1` | LLM-KG-RAG | 90 | -0.091 | [-0.242, +0.074] | 0.197 |
| gemma-4-26b-a4b-it | H3 | `abstention_f1` | Scaffold-KG-RAG | 90 | +0.024 | [-0.069, +0.115] | 0.383 |
<!-- results:end -->

### Findings

P-values are Holm-corrected within each hypothesis and model unless marked uncorrected.

- **H1 is not supported.** Sentic-KG-RAG scored below LLM only on Indian news for both models: 0.502 against 0.574 on 31B, and 0.399 against 0.556 on 26B. Neither gap is significant. On 26B it was significantly worse than Vector RAG (p = 0.017), and its turn-0 accuracy was below LLM only (uncorrected p = 0.015).
- **H2 is supported on 31B only, and SenticNet is not the cause.** On items that both arms first answered correctly, BFR@3 fell from 12.3% to 0 (p = 0.047). Scaffold-KG-RAG has no SenticNet values and also reached 0. On 26B the change was not significant (p = 1.0).
- **H3 is supported on 31B only.** Abstention F1 was 0.867, above all four other arms, including Scaffold-KG-RAG (0.650, p = 0.026). On 26B it was 0.500, below Vector RAG (0.727, p = 0.001), because the arm abstained on 36% of answerable items.
- **The smaller model did not benefit more.** On shared items, Sentic-KG-RAG lowered BFR@3 against LLM only by 12.3 points on 31B and 6.8 on 26B. The difference is -5.5 points, 95% interval -25.0 to 12.8.
- **Entity masking changed no label.** India macro-F1 moved by 0.000 on both models. Only 3 of the 37 Indian items contain a colliding name, so a small effect cannot be ruled out.

## Design

| Split | Source | Items | Gold labels |
|---|---|---|---|
| Global baseline | `takala/financial_phrasebank`, all-agree subset | 125 | positive, negative, neutral |
| Indian market | `kdave/Indian_Financial_News`, `Summary` column | 125 | positive, negative, neutral |
| Boundary | Entity-mismatched or generic snippets | 50 | abstain |

- **Leakage control.** Retrieval uses a separate reference corpus of up to 300 texts per source. Near-duplicates of evaluation items are removed. For boundary items, retrieved evidence that names the target is masked.
- **LLM-KG-RAG.** Reference texts are clustered by K-means within each label. An LLM merges each cluster and extracts triples. Nodes merge by normalized entity and sentiment.
- **Scaffold-KG-RAG.** The ablation. It uses the same two stages, triples and checks as Sentic-KG-RAG, but no prompt contains SenticNet values.
- **Sentic-KG-RAG.** Stage 1 proposes concepts, evidence triples and a graph path. Code removes concepts and triple ids that were not supplied, and fills in SenticNet values from the lexicon. Stage 2 sees only that scaffold.

### Entity masking

SenticNet is a general-language lexicon, so some names collide with ordinary words. `RELIANCE.NS` matches "reliance" (+0.925), and Titan, Hero and Trent also have entries. With `mask_entities=True`, the enricher hides these tokens before lookup and records them in `masked_tokens`:

- Tickers with an exchange suffix, `*.NS` and `*.BO`.
- All-caps tokens of 2 to 10 characters, except in all-caps headlines. `COVID` and `CAGR` are kept because their entries match their financial meaning. The joined spelling `COVID19` is still hidden, in 7 of 12,590 dataset texts and in none of the 37 scored Indian items.
- Reliance, Titan, Hero, Trent, IndusInd, Sensex and Nifty, only when capitalized.

The rule also hides acronyms such as PAT (profit after tax), which SenticNet reads as the verb "pat". It can hide a sentence that starts with the ordinary word "Reliance". Masking applies to the evidence and to the graph nodes. The graph, retrieval and prompts stay the same.

### Metric definitions

- **Macro-F1** averages the three sentiment classes over answerable items. Abstaining or returning an invalid reply counts as an error.
- **BFR@k** is the share of initially correct items whose label is wrong at turn k. An item that flips and recovers is not counted at the later turn.
- **Survival** is the share of items that have never flipped, so it can be lower than 1 - BFR@k.
- **BFR@3 common** in `summary.csv` uses only the items that every arm answered correctly at turn 0.
- **Scale contrast** compares the drop in BFR@3 from LLM only to Sentic-KG-RAG between two models, with items resampled jointly.
- **KG grounding** is the share of predictions that cite a retrieved triple. For Sentic-KG-RAG, the cited triple must also be on the verified Stage 1 path.
- **Paired comparisons** test Sentic-KG-RAG against each other arm: H1 on Indian items, H2 on items that both arms answered correctly at turn 0, and H3 on the abstain decision over all items. The tests were fixed before the first scored live run.
- **Error cases** in `cases.json` are the first match by `sample_id` for fixed rules, with the number of matches. Gains and losses are both listed.
- **Invalid** replies are never counted as abstentions.

### Differences from Huang et al. (ICDMW 2025)

This arm is an adaptation, not an exact replication. It uses `bge-small-en-v1.5` in place of `text-embedding-ada-002`, retrieves up to two hops, always supplies the original evidence, and omits the LLM sufficiency check and fallback. The authors' own code is at <https://github.com/Zihao-inorganic/financial-sentiment-kg-rag>.

## Documentation

- [docs/architecture.md](docs/architecture.md) — module responsibilities, Mermaid diagrams, and DuckDB schema
- [docs/setup.md](docs/setup.md) — step-by-step installation, `.env` configuration, and troubleshooting
- [docs/api-reference.md](docs/api-reference.md) — CLI flags, `configs/experiment.yaml` schema, artifact schemas, and JSON contracts
- [docs/development-guide.md](docs/development-guide.md) — testing, developer commands, adding arms, and LaTeX report builds
- [docs/deployment.md](docs/deployment.md) — running and operating the Streamlit trace viewer safely
- [docs/security.md](docs/security.md) — secrets handling, dataset redistribution cautions, and input safety

## Limitations

- The dataset card for the Indian split says that its labels came from a GPT tool for Google Sheets. Each run writes `artifacts/runs/india_label_audit.csv`. Audit it by hand before drawing conclusions about hypothesis 1.
- SenticNet coverage has gaps. SenticNet 9 has no entry for "bankruptcy", so the enricher maps it to "bankrupt". The ticker "RELIANCE.NS" matches the common word "reliance" (+0.925).
- SenticNet polarity describes general language. It scores "bank" at -0.858 and "default" at +0.648. It also scores words inside company names, such as "Falster Pumps" at -0.839.
- LLM-KG-RAG and Sentic-KG-RAG differ in both enrichment and prompting stages. Only the comparison with Scaffold-KG-RAG isolates SenticNet.
- The pressure script always contradicts a correct answer, so a low flip rate can also mean rigidity.
- The COLM and EMNLP papers study hidden states. This project observes outputs only.
- Targets come from a capitalization heuristic, so some items use a generic target.
- The published run has 90 items per model, one seed and one split. Small differences cannot be resolved at this size.

## Data and licences

The code is under the MIT licence in [LICENSE](LICENSE). The licence does not cover the datasets or SenticNet. PhraseBank is CC BY-NC-SA 3.0. SenticNet is free for non-commercial use only. The Indian news dataset states no licence. The DuckDB file contains dataset text once a live run finishes, so `.gitignore` excludes it. `india_label_audit.csv` and the `cases.json` files contain dataset text too, and the `kg_graph.json` files hold facts extracted from it, so they are not in this repository. Each run writes them under `artifacts/runs/`. The bundled fixture is synthetic and its companies are fictional.

## Contributing and Security

- Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- To report security vulnerabilities privately, see [SECURITY.md](SECURITY.md).
- Release history is tracked in [CHANGELOG.md](CHANGELOG.md).

## Future Work

- Complete the full 300-item design across additional seeds and model families.
- Perform manual human auditing of `artifacts/runs/india_label_audit.csv` before drawing strong conclusions on H1.
- Separate pressure rigidity from robustness by adding neutral/confirming follow-up turns alongside contrarian pushback.

## References

- Z. Huang, K. Du, X. Zhang, R. Mao, E. Cambria. Combining LLM-Generated Knowledge Graphs with RAG for Financial Sentiment Extraction. ICDMW 2025. doi:10.1109/ICDMW69685.2025.00250
- Z. Huang, R. Mao, P. Xie, A. Chattopadhyay, E. Cambria. How Conversational Pressure Alters Belief in Large Language Models: A Hidden State Boundary Perspective. COLM 2026. doi:10.52202/087202-0833
- Z. Huang, R. Mao, Y. Jiang, E. Cambria. Uncovering the Knowledge Boundaries and Mechanistic "Knob" of LLMs. Findings of EMNLP 2026.
- R. Mao, Z. Huang, X. Zhang, E. Cambria. Neurosymbolic AI: fundamental learning for context engineering in computational linguistics. npj Artificial Intelligence 2, 67 (2026).
- E. Cambria, R. Mao, X. Zhang, L. Xiao, T. Shen, A. Anand. SenticNet 9: Generative Commonsense for Emotion AI via Conceptual Primitive Discovery and Time Shift Mechanism. IEEE TCSS 13(3), 4086-4095 (2026).
