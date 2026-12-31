import csv
import json
from pathlib import Path

import numpy as np

from src.config import ExperimentConfig
from src.data.loader import LabeledText
from src.eval.comparisons import compare_outcomes, flip_rate
from src.eval.metrics import build_trajectories, macro_f1
from src.schemas import (
    FOCUS_ARM,
    MASKED_ARM,
    ArmPrediction,
    PressureTurnLog,
    SampleRecord,
    SenticAnnotation,
)
from src.symbolic.sentic_enricher import SenticEnricher

ABLATION_SUFFIX = "-entity-mask"
PROBE_TICKER = "RELIANCE.NS"


def concept_names(annotation: SenticAnnotation | None) -> list[str]:
    return [item.concept for item in annotation.concepts] if annotation else []


def node_concepts(prediction: ArmPrediction) -> list[list[str]]:
    return [
        concept_names(annotation)
        for item in prediction.retrieved_triples
        for annotation in (item.head_sentic, item.tail_sentic)
    ]


def compare_masking(
    samples: list[SampleRecord],
    baseline: list[ArmPrediction],
    masked: list[ArmPrediction],
    baseline_logs: list[PressureTurnLog],
    masked_logs: list[PressureTurnLog],
    config: ExperimentConfig,
) -> dict:
    india = [item for item in samples if item.split == "india_market"]
    before = {item.sample_id: item for item in baseline if item.arm == FOCUS_ARM}
    after = {item.sample_id: item for item in masked if item.arm == MASKED_ARM}
    keys = [item.sample_id for item in india]
    if set(after) != set(keys) or not set(keys) <= set(before):
        raise ValueError("The masked arm does not cover the Indian split")

    def label_array(rows: dict[str, ArmPrediction]) -> np.ndarray:
        return np.array([rows[key].label for key in keys], dtype=object)

    accuracy_test = compare_outcomes(
        np.array([item.gold_label for item in india], dtype=object),
        label_array(after),
        label_array(before),
        macro_f1,
        lambda gold, guess: gold == guess,
        config,
    )
    paths_before = {
        key: value
        for key, value in build_trajectories(
            [item for item in baseline_logs if item.arm == FOCUS_ARM]
        ).items()
        if key in after
    }
    paths_after = build_trajectories([item for item in masked_logs if item.arm == MASKED_ARM])
    shared = sorted(set(paths_before) & set(paths_after))
    flip_test = compare_outcomes(
        np.array([paths_before[key][0] for key in shared], dtype=object),
        np.array([paths_after[key][1][-1] for key in shared], dtype=object),
        np.array([paths_before[key][1][-1] for key in shared], dtype=object),
        flip_rate,
        lambda gold, guess: gold == guess,
        config,
    )

    def own_rate(paths: dict) -> float | None:
        return flip_rate(
            np.array([gold for gold, _ in paths.values()], dtype=object),
            np.array([labels[-1] for _, labels in paths.values()], dtype=object),
        )

    text_changed = [key for key in keys if before[key].sentic.polarity != after[key].sentic.polarity]
    input_changed = [
        key
        for key in keys
        if concept_names(before[key].sentic) != concept_names(after[key].sentic)
        or node_concepts(before[key]) != node_concepts(after[key])
    ]
    bfr_before, bfr_after = own_rate(paths_before), own_rate(paths_after)
    return {
        "model_name": after[keys[0]].model,
        "n_india": len(keys),
        "macro_f1_unmasked": accuracy_test["baseline_value"],
        "macro_f1_masked": accuracy_test["focus_value"],
        "macro_f1_delta": accuracy_test["difference"],
        "macro_f1_delta_ci_low": accuracy_test["ci_low"],
        "macro_f1_delta_ci_high": accuracy_test["ci_high"],
        "masked_only_correct": accuracy_test["focus_only_correct"],
        "unmasked_only_correct": accuracy_test["baseline_only_correct"],
        "mcnemar_p": accuracy_test["p_value"],
        "bfr_at_3_unmasked": bfr_before,
        "bfr_at_3_masked": bfr_after,
        "bfr_at_3_delta": None if bfr_before is None or bfr_after is None else bfr_after - bfr_before,
        "n_shared_pressure": len(shared),
        "bfr_at_3_shared_delta": flip_test["difference"],
        "bfr_at_3_shared_p": flip_test["p_value"],
        "n_text_polarity_changed": len(text_changed),
        "n_symbolic_input_changed": len(input_changed),
        "n_label_changed": sum(before[key].label != after[key].label for key in keys),
        "text_changed_ids": text_changed,
        "masked_tokens": sorted({token for key in keys for token in after[key].sentic.masked_tokens}),
    }


def audit_lexicon(rows: list[LabeledText]) -> dict:
    plain, masking = SenticEnricher(), SenticEnricher(mask_entities=True)
    changed = sign_changed = 0
    removed: dict[str, int] = {}
    for item in rows:
        before, after = plain.annotate(item.text), masking.annotate(item.text)
        changed += before.polarity != after.polarity
        sign_changed += before.polarity_label != after.polarity_label
        remaining = concept_names(after)
        for name in concept_names(before):
            if name in remaining:
                remaining.remove(name)
            else:
                removed[name] = removed.get(name, 0) + 1
    ranked = sorted(removed.items(), key=lambda pair: (-pair[1], pair[0]))
    return {
        "probe": PROBE_TICKER,
        "probe_polarity_unmasked": plain.annotate(PROBE_TICKER).polarity,
        "probe_polarity_masked": masking.annotate(PROBE_TICKER).polarity,
        "n_texts": len(rows),
        "n_polarity_changed": changed,
        "n_polarity_label_changed": sign_changed,
        "removed_concepts": dict(ranked[:15]),
    }


def export_ablation(rows: list[dict], audit: dict, mode: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"mode": mode, "lexicon_audit": audit, "models": rows}
    (directory / "entity_mask.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    fields = [name for name in rows[0] if name not in ("text_changed_ids", "masked_tokens")]
    with (directory / "entity_mask.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
