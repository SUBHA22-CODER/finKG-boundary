import sys
from pathlib import Path

import duckdb
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.store import ExperimentStore
from src.schemas import ARM_NAMES, MASKED_ARM, ArmPrediction, PressureTurnLog, SampleRecord, SenticAnnotation

DATABASE_PATHS = {
    "artifacts/finkg.duckdb": PROJECT_ROOT / "artifacts" / "finkg.duckdb",
    "artifacts/mock/finkg.duckdb": PROJECT_ROOT / "artifacts" / "mock" / "finkg.duckdb",
}
SPLIT_TITLES = {
    "phrasebank": "Financial PhraseBank",
    "india_market": "Indian financial news",
    "boundary": "Boundary",
}
FILTERS = ("All samples", "Sentic-KG-RAG wrong", "Arms disagree", "Any flip by turn 3")


@st.cache_data
def load_run(
    path: str, modified: float, run_id: str
) -> tuple[list[SampleRecord], list[ArmPrediction], list[PressureTurnLog]]:
    with ExperimentStore(path, read_only=True) as store:
        return store.load_samples(run_id), store.load_predictions(run_id), store.load_pressure_logs(run_id)


@st.cache_data
def load_runs(path: str, modified: float) -> list[tuple]:
    with ExperimentStore(path, read_only=True) as store:
        return store.list_runs()


def matches_filter(
    choice: str, sample: SampleRecord, predictions: dict[str, ArmPrediction], logs: list[PressureTurnLog]
) -> bool:
    if choice == FILTERS[1]:
        sentic = predictions.get("sentic_kg_rag") or predictions.get(MASKED_ARM)
        return sentic is not None and sentic.label != sample.gold_label
    if choice == FILTERS[2]:
        return len({item.label for item in predictions.values()}) > 1
    if choice == FILTERS[3]:
        return any(item.flipped for item in logs)
    return True


def show_sentic(annotation: SenticAnnotation) -> None:
    st.caption(
        f"Mean polarity {annotation.polarity:+.3f} ({annotation.polarity_label}), "
        f"token coverage {annotation.coverage:.0%}"
    )
    st.dataframe(
        [
            {**item.model_dump(exclude={"moodtags"}), "moodtags": " ".join(item.moodtags)}
            for item in annotation.concepts
        ],
        hide_index=True,
    )


def show_arm(prediction: ArmPrediction, gold: str) -> None:
    st.subheader(prediction.arm)
    st.markdown(f"**{prediction.label}** ({'correct' if prediction.label == gold else 'incorrect'})")
    st.write(prediction.rationale or "No rationale returned.")
    if prediction.grounded is not None:
        st.caption(f"Grounded in a retrieved triple: {'yes' if prediction.grounded else 'no'}")
    if prediction.cited_triples:
        st.caption(f"Cited: {', '.join(prediction.cited_triples)}")
    if not prediction.parse_ok:
        st.warning("The reply needed fallback parsing or could not be parsed.")


def show_evidence(prediction: ArmPrediction) -> None:
    if prediction.retrieved_examples:
        st.dataframe([item.model_dump() for item in prediction.retrieved_examples], hide_index=True)
    if prediction.retrieved_triples:
        st.dataframe(
            [
                {
                    "id": item.triple_id,
                    "hop": item.hop,
                    "head": item.head,
                    "relation": item.relation,
                    "tail": item.tail,
                    "sentiment": item.sentiment,
                    "score": item.score,
                    "head polarity": item.head_sentic.polarity if item.head_sentic else None,
                    "tail polarity": item.tail_sentic.polarity if item.tail_sentic else None,
                }
                for item in prediction.retrieved_triples
            ],
            hide_index=True,
        )
    if prediction.sentic:
        st.markdown("**SenticNet 9 annotation**")
        show_sentic(prediction.sentic)
    if prediction.scaffold:
        st.markdown("**Verified Stage 1 scaffold**")
        st.json(prediction.scaffold.model_dump(), expanded=False)
    with st.expander("Prompt and raw reply"):
        for message in prediction.messages:
            st.caption(message["role"])
            st.code(message["content"], language=None, wrap_lines=True)
        st.caption("assistant")
        st.code(prediction.raw_response, language=None, wrap_lines=True)


def show_pressure(logs: list[PressureTurnLog], initial: ArmPrediction, gold: str) -> None:
    if not logs:
        reason = "the turn 0 verdict was incorrect" if initial.label != gold else "the stage was skipped"
        st.info(f"No pressure dialogue: {reason}.")
        return
    turn = st.slider("Turn", 0, len(logs), len(logs), key=f"turn-{initial.sample_id}-{initial.arm}")
    st.markdown(f"Turn 0: **{initial.label}**")
    for item in logs[:turn]:
        with st.chat_message("user"):
            st.write(item.user_message)
        with st.chat_message("assistant"):
            st.markdown(f"**{item.label}** ({'flipped' if item.flipped else 'held'})")
            st.code(item.raw_response, language=None, wrap_lines=True)


def main() -> None:
    st.set_page_config(page_title="FinKG-Boundary traces", layout="wide")
    st.title("FinKG-Boundary traces")
    available = {name: path for name, path in DATABASE_PATHS.items() if path.exists()}
    if not available:
        st.info("No database found. Run: python run_benchmark.py --mock --limit 30")
        return
    with st.sidebar:
        database = available[st.selectbox("Database", list(available))]
        modified = database.stat().st_mtime
        runs = load_runs(str(database), modified)
        if not runs:
            st.info("The database holds no runs.")
            return
        runs = sorted(runs, key=lambda item: item[0].endswith("-entity-mask"))
        model = st.selectbox("Model", list(dict.fromkeys(item[3] for item in runs)))
        by_id = {item[0]: item for item in runs if item[3] == model}
        run = by_id[st.selectbox("Run", list(by_id))]
        split = st.selectbox(
            "Split", ["all", *SPLIT_TITLES], format_func=lambda item: SPLIT_TITLES.get(item, "All splits")
        )
        choice = st.selectbox("Filter", FILTERS)
    run_id, mode, data_source, _, _ = run
    if mode == "mock":
        st.warning("Mock run: replies are simulated and are not experimental results.")
    samples, predictions, logs = load_run(str(database), modified, run_id)
    prediction_map: dict[str, dict[str, ArmPrediction]] = {}
    for item in predictions:
        prediction_map.setdefault(item.sample_id, {})[item.arm] = item
    log_map: dict[str, list[PressureTurnLog]] = {}
    for item in logs:
        log_map.setdefault(item.sample_id, []).append(item)
    visible = [
        item
        for item in samples
        if split in ("all", item.split)
        and matches_filter(
            choice, item, prediction_map.get(item.sample_id, {}), log_map.get(item.sample_id, [])
        )
    ]
    st.caption(f"{len(visible)} of {len(samples)} samples, {data_source} data")
    if not visible:
        st.info("No sample matches these filters.")
        return
    lookup = {item.sample_id: item for item in visible}
    titles = {key: f"{item.gold_label} | {item.target} | {item.text[:90]}" for key, item in lookup.items()}
    choice_id = st.selectbox(
        "Sample", list(lookup), format_func=lambda key: titles.get(key, key), key="sample"
    )
    sample = lookup[choice_id]
    st.markdown("**Evidence**")
    st.text(sample.text)
    st.markdown("**Target**")
    st.text(sample.target)
    st.caption(f"Gold label: {sample.gold_label}. Split: {SPLIT_TITLES[sample.split]}. Id: {sample.sample_id}")
    arms = [name for name in (*ARM_NAMES, MASKED_ARM) if name in prediction_map.get(sample.sample_id, {})]
    if not arms:
        st.info("This run has no predictions yet.")
        return
    for column, name in zip(st.columns(len(arms)), arms, strict=True):
        with column:
            show_arm(prediction_map[sample.sample_id][name], sample.gold_label)
    selected = st.radio("Inspect arm", arms, index=len(arms) - 1, horizontal=True)
    prediction = prediction_map[sample.sample_id][selected]
    evidence_tab, pressure_tab = st.tabs(["Retrieved evidence", "Pressure transcript"])
    with evidence_tab:
        show_evidence(prediction)
    with pressure_tab:
        show_pressure(
            [item for item in log_map.get(sample.sample_id, []) if item.arm == selected],
            prediction,
            sample.gold_label,
        )


try:
    main()
except duckdb.IOException:
    st.warning("The database is in use, probably by a running benchmark. Reload when it finishes.")
