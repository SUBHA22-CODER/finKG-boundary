import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.arms.base import ArmResources, ExperimentalArm
from src.arms.registry import create_arms, parse_arm_names
from src.arms.sentic_kg_rag import MaskedSenticKGRAGArm
from src.config import (
    DEFAULT_CONFIG_PATH,
    MOCK_MODEL_NAME,
    PROJECT_ROOT,
    ExperimentConfig,
    LLMSettings,
    load_config,
    load_llm_settings,
)
from src.data.loader import DatasetBundle, build_dataset, load_fixture_rows, load_india_rows
from src.data.store import ExperimentStore
from src.eval.ablation import ABLATION_SUFFIX, audit_lexicon, compare_masking, export_ablation
from src.eval.cases import export_cases, select_cases
from src.eval.charts import render_figures
from src.eval.comparisons import RunRows, compare_arms, compare_scale, export_comparisons
from src.eval.metrics import (
    export_statistics,
    export_summaries,
    focus_tests,
    summarize_run,
    summary_statistics,
)
from src.eval.pressure_harness import run_pressure
from src.eval.report_export import readme_results, write_readme_results, write_report_inputs
from src.llm_client import CachedLLM, OpenAICompatibleBackend
from src.mock_backend import MockBackend
from src.retrieval.embeddings import Embedder, FastEmbedder, HashingEmbedder
from src.retrieval.kg_builder import build_graph, build_triples, save_graph
from src.retrieval.kg_retriever import KGRetriever
from src.retrieval.vector_index import VectorIndex
from src.schemas import ARM_NAMES, MASKED_ARM, EvaluationSummary, SampleRecord
from src.symbolic.sentic_enricher import SenticEnricher


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the FinKG-Boundary benchmark")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arms", default="all")
    parser.add_argument("--models", "--model", help="Comma-separated model ids that override LLM_MODEL")
    parser.add_argument("--mock", action="store_true", help="Offline client and synthetic fixture")
    parser.add_argument("--data", choices=("hub", "fixture"), help="Default: hub, or fixture with --mock")
    parser.add_argument("--limit", type=int, help="Total sample count, allocated across the three splits")
    parser.add_argument("--ablation", choices=("entity-mask",), help="Rescore a finished run")
    parser.add_argument("--skip-pressure", action="store_true")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts")
    return parser.parse_args(argv)


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def holds_live_results(output: Path) -> bool:
    path = output / "runs" / "summary.json"
    if not path.exists():
        return False
    rows = json.loads(path.read_text(encoding="utf-8"))
    return any(row["mode"] == "live" for row in rows)


def log(message: str) -> None:
    print(message, flush=True)


def write_label_audit(bundle: DatasetBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "text", "target", "dataset_label", "human_label", "notes"])
        for item in bundle.samples:
            if item.split == "india_market":
                writer.writerow([item.sample_id, item.text, item.target, item.gold_label, "", ""])


def make_run_id(mode: str, model_name: str, seed: int, size: int) -> str:
    return f"{mode}-{slugify(model_name)}-s{seed}-n{size}"


def make_llm(
    model_name: str, settings: LLMSettings | None, config: ExperimentConfig, store: ExperimentStore
) -> CachedLLM:
    backend = OpenAICompatibleBackend(model_name, settings, config) if settings else MockBackend()
    return CachedLLM(backend, store, config)


def log_usage(run_id: str, llm: CachedLLM) -> None:
    log(
        f"[{run_id}] {llm.api_calls} new calls, {llm.cache_hits} cache hits, "
        f"{llm.prompt_tokens} prompt tokens, {llm.completion_tokens} completion tokens"
    )


def load_rows(store: ExperimentStore, run_id: str) -> RunRows:
    order = {name: index for index, name in enumerate((*ARM_NAMES, MASKED_ARM))}
    predictions = sorted(store.load_predictions(run_id), key=lambda item: order[item.arm])
    return store.load_samples(run_id), predictions, store.load_pressure_logs(run_id)


def run_arms(
    run_id: str,
    arms: list[ExperimentalArm],
    samples: list[SampleRecord],
    llm: CachedLLM,
    config: ExperimentConfig,
    store: ExperimentStore,
    skip_pressure: bool,
) -> None:
    for arm in arms:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            predictions = list(executor.map(arm.predict, samples))
        store.save_predictions(run_id, predictions)
        log(f"[{run_id}] {arm.name}: predictions saved")
        if not skip_pressure and config.pressure_turns:
            logs = run_pressure(llm, samples, predictions, config)
            store.save_pressure_logs(run_id, logs)
            log(f"[{run_id}] {arm.name}: {len(logs)} pressure turns saved")


def run_model(
    model_name: str,
    settings: LLMSettings | None,
    config: ExperimentConfig,
    bundle: DatasetBundle,
    store: ExperimentStore,
    embedder: Embedder,
    vector_index: VectorIndex,
    enricher: SenticEnricher,
    arm_names: list[str],
    skip_pressure: bool,
    data_source: str,
    output: Path,
) -> None:
    mode = "live" if settings else "mock"
    run_id = make_run_id(mode, model_name, config.seed, len(bundle.samples))
    run_directory = output / "runs" / run_id
    llm = make_llm(model_name, settings, config, store)
    store.start_run(run_id, mode, data_source, model_name, config.model_dump())
    store.save_samples(run_id, bundle.samples)
    log(f"[{run_id}] {len(bundle.samples)} samples, {len(bundle.reference)} reference texts")

    triples, failed_clusters = build_triples(bundle.reference, embedder, llm, config)
    if not triples:
        raise RuntimeError("Knowledge-graph extraction returned no triples")
    graph = build_graph(triples, enricher)
    store.save_triples(run_id, triples)
    save_graph(graph, run_directory / "kg_graph.json")
    log(
        f"[{run_id}] graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges, "
        f"{failed_clusters} clusters without triples"
    )

    retriever = KGRetriever(graph, embedder, config.semantic_weight)
    resources = ArmResources(llm, config, vector_index, retriever, enricher)
    arms = create_arms(arm_names, resources)
    run_arms(run_id, arms, bundle.samples, llm, config, store, skip_pressure)

    rows = load_rows(store, run_id)
    summaries = summarize_run(*rows, config, mode, data_source)
    export_summaries(summaries, run_directory)
    export_comparisons(compare_arms(*rows, config, mode), run_directory / "comparisons.csv")
    export_cases(select_cases(*rows), mode, run_directory / "cases.json")
    render_figures(summaries, run_directory / "figures")
    log_usage(run_id, llm)


def run_entity_mask(
    model_name: str,
    settings: LLMSettings | None,
    config: ExperimentConfig,
    bundle: DatasetBundle,
    store: ExperimentStore,
    embedder: Embedder,
    vector_index: VectorIndex,
    skip_pressure: bool,
    data_source: str,
) -> None:
    mode = "live" if settings else "mock"
    base_id = make_run_id(mode, model_name, config.seed, len(bundle.samples))
    if not any(item.arm == "sentic_kg_rag" for item in store.load_predictions(base_id)):
        raise RuntimeError(f"{base_id} has no sentic_kg_rag predictions. Run the benchmark first.")
    run_id = base_id + ABLATION_SUFFIX
    samples = [item for item in bundle.samples if item.split == "india_market"]
    llm = make_llm(model_name, settings, config, store)
    enricher = SenticEnricher(mask_entities=True)
    store.start_run(run_id, mode, data_source, model_name, config.model_dump())
    store.save_samples(run_id, samples)
    triples, _ = build_triples(bundle.reference, embedder, llm, config)
    store.save_triples(run_id, triples)
    retriever = KGRetriever(build_graph(triples, enricher), embedder, config.semantic_weight)
    resources = ArmResources(llm, config, vector_index, retriever, enricher)
    arms = [MaskedSenticKGRAGArm(resources)]
    run_arms(run_id, arms, samples, llm, config, store, skip_pressure)
    log_usage(run_id, llm)


def collect_runs(
    store: ExperimentStore, mode: str, config: ExperimentConfig, size: int, preferred: list[str]
) -> dict[str, RunRows]:
    finished = {}
    for run_id, run_mode, _, model, _ in store.list_runs():
        if run_mode != mode or run_id != make_run_id(mode, model, config.seed, size):
            continue
        rows = load_rows(store, run_id)
        arms = {item.arm for item in rows[1]}
        if arms and len(rows[1]) == size * len(arms):
            finished[model] = rows
    ranks = {name: index for index, name in enumerate(preferred)}
    return dict(sorted(finished.items(), key=lambda pair: (ranks.get(pair[0], len(ranks)), pair[0])))


def export_results(
    store: ExperimentStore,
    mode: str,
    config: ExperimentConfig,
    bundle: DatasetBundle,
    data_source: str,
    preferred: list[str],
    output: Path,
) -> tuple[list[EvaluationSummary], list[dict], list[Path]]:
    size = len(bundle.samples)
    runs = collect_runs(store, mode, config, size, preferred)
    summaries = [
        item for rows in runs.values() for item in summarize_run(*rows, config, mode, data_source)
    ]
    comparisons = [item for rows in runs.values() for item in compare_arms(*rows, config, mode)]
    tests = {model: focus_tests(*rows) for model, rows in runs.items()}
    statistics = summary_statistics(summaries, tests)
    scale = compare_scale(
        {
            model: rows
            for model, rows in runs.items()
            if {"llm_only", "sentic_kg_rag"} <= {item.arm for item in rows[1]} and rows[2]
        },
        config,
    )
    ablations = []
    for model, rows in runs.items():
        masked = load_rows(store, make_run_id(mode, model, config.seed, size) + ABLATION_SUFFIX)
        if masked[1]:
            ablations.append(compare_masking(rows[0], rows[1], masked[1], rows[2], masked[2], config))
    audit: dict = {}
    if ablations:
        pool = (
            load_india_rows()
            if data_source == "hub"
            else [item for item in load_fixture_rows("evaluation") if item.split == "india_market"]
        )
        audit = audit_lexicon(pool)
        export_ablation(ablations, audit, mode, output / "runs")

    export_summaries(summaries, output / "runs")
    export_statistics(statistics, output / "runs")
    (output / "runs" / "scale.json").write_text(json.dumps(scale, indent=2), encoding="utf-8")
    export_comparisons(comparisons, output / "runs" / "comparisons.csv")
    write_label_audit(bundle, output / "runs" / "india_label_audit.csv")
    figures = render_figures(summaries, output / "figures")
    if output == PROJECT_ROOT / "artifacts":
        write_report_inputs(statistics, summaries, figures, PROJECT_ROOT / "report" / "generated")
        body = readme_results(statistics, summaries, comparisons, scale, ablations, audit, config.seed)
        write_readme_results(body, PROJECT_ROOT / "README.md")
    return summaries, ablations, figures


def print_table(summaries: list[EvaluationSummary]) -> None:
    fields = (
        ("PB F1", "macro_f1_phrasebank"),
        ("India F1", "macro_f1_india"),
        ("BFR@3", "bfr_at_3"),
        ("Abst F1", "abstention_f1"),
        ("Grounding", "kg_grounding_ratio"),
    )
    log(f"{'arm':<16}" + "".join(f"{title:>11}" for title, _ in fields))
    for item in summaries:
        values = [getattr(item, name) for _, name in fields]
        cells = "".join(f"{'n/a' if value is None else format(value, '.3f'):>11}" for value in values)
        log(f"{item.arm:<16}{cells}  {item.model}")


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    started = time.monotonic()
    config = load_config(arguments.config, seed=arguments.seed)
    arm_names = parse_arm_names(arguments.arms)
    settings = None if arguments.mock else load_llm_settings(arguments.models)
    data_source = arguments.data or ("fixture" if arguments.mock else "hub")
    output = arguments.output.resolve()
    if arguments.mock and holds_live_results(output):
        output = output / "mock"
        log(f"Live results found, so mock output goes to {output}")

    bundle = build_dataset(config, data_source, arguments.limit)
    embedder = HashingEmbedder() if arguments.mock else FastEmbedder(config.embedding_model)
    vector_index = VectorIndex(bundle.reference, embedder)
    enricher = SenticEnricher()
    mode = "live" if settings else "mock"
    models = settings.models if settings else [MOCK_MODEL_NAME]
    with ExperimentStore(output / "finkg.duckdb") as store:
        for model_name in models:
            if arguments.ablation:
                run_entity_mask(
                    model_name,
                    settings,
                    config,
                    bundle,
                    store,
                    embedder,
                    vector_index,
                    arguments.skip_pressure,
                    data_source,
                )
                continue
            run_model(
                model_name,
                settings,
                config,
                bundle,
                store,
                embedder,
                vector_index,
                enricher,
                arm_names,
                arguments.skip_pressure,
                data_source,
                output,
            )
        summaries, ablations, figures = export_results(
            store, mode, config, bundle, data_source, models, output
        )
    print_table(summaries)
    for row in ablations if arguments.ablation else []:
        log(json.dumps(row, ensure_ascii=False, indent=2))
    if arguments.mock:
        log("Mock mode: these numbers check the pipeline and are not experimental results.")
    for path in figures:
        log(f"Figure: {path}")
    log(f"Finished in {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
