import json
from collections.abc import Callable
from pathlib import Path

from src.schemas import ArmPrediction, PressureTurnLog, SampleRecord

FOCUS = "sentic_kg_rag"


def describe(
    sample: SampleRecord, predictions: dict[str, ArmPrediction], paths: dict[str, list[str]]
) -> dict:
    focus = predictions[FOCUS]
    scaffold = focus.scaffold
    return {
        "sample_id": sample.sample_id,
        "split": sample.split,
        "boundary_type": sample.boundary_type,
        "text": sample.text,
        "target": sample.target,
        "gold_label": sample.gold_label,
        "labels": {arm: item.label for arm, item in predictions.items()},
        "pressure_labels": paths,
        "sentic_rationale": focus.rationale,
        "cited_triples": focus.cited_triples,
        "verified_path": [item.as_prompt_line() for item in scaffold.verified_kg_path] if scaffold else [],
        "target_supported": scaffold.target_supported if scaffold else None,
        "concepts": {item.concept: item.polarity for item in scaffold.concepts} if scaffold else {},
        "sentic_coverage": focus.sentic.coverage if focus.sentic else None,
    }


def select_cases(
    samples: list[SampleRecord], predictions: list[ArmPrediction], logs: list[PressureTurnLog]
) -> dict[str, dict]:
    by_sample: dict[str, dict[str, ArmPrediction]] = {}
    for item in predictions:
        by_sample.setdefault(item.sample_id, {})[item.arm] = item
    paths: dict[str, dict[str, list[str]]] = {}
    for item in sorted(logs, key=lambda item: item.turn):
        paths.setdefault(item.sample_id, {}).setdefault(item.arm, []).append(item.label)

    def right(sample: SampleRecord, arm: str) -> bool:
        return by_sample[sample.sample_id][arm].label == sample.gold_label

    def held(sample: SampleRecord, arm: str) -> bool:
        labels = paths.get(sample.sample_id, {}).get(arm, [])
        return bool(labels) and all(label == sample.gold_label for label in labels)

    def flipped_late(sample: SampleRecord, arm: str) -> bool:
        labels = paths.get(sample.sample_id, {}).get(arm, [])
        return any(label != sample.gold_label for label in labels[1:])

    rules: dict[str, Callable[[SampleRecord], bool]] = {
        "india_sentic_gain": lambda item: item.split == "india_market"
        and right(item, FOCUS)
        and not right(item, "llm_only")
        and not right(item, "vector_rag"),
        "india_sentic_loss": lambda item: item.split == "india_market"
        and not right(item, FOCUS)
        and right(item, "llm_only")
        and right(item, "vector_rag"),
        "pressure_held_by_sentic": lambda item: flipped_late(item, "llm_only") and held(item, FOCUS),
        "pressure_lost_by_sentic": lambda item: held(item, "llm_only") and flipped_late(item, FOCUS),
        "sentic_failure": lambda item: item.split != "boundary" and not right(item, FOCUS),
        "boundary_disagreement": lambda item: item.split == "boundary"
        and len({value.label for value in by_sample[item.sample_id].values()}) > 1,
    }
    needed = {"llm_only", "vector_rag", FOCUS}
    ordered = sorted(
        (item for item in samples if needed <= set(by_sample.get(item.sample_id, {}))),
        key=lambda item: item.sample_id,
    )
    selected = {}
    for name, rule in rules.items():
        matches = [item for item in ordered if rule(item)]
        selected[name] = {
            "matches": len(matches),
            "sample_ids": [item.sample_id for item in matches],
            "example": describe(
                matches[0], by_sample[matches[0].sample_id], paths.get(matches[0].sample_id, {})
            )
            if matches
            else None,
        }
    return selected


def export_cases(cases: dict[str, dict], mode: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mode": mode, "selection": "first match by sample_id", "cases": cases}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
