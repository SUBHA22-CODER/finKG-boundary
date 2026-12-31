import csv
import json
from collections.abc import Callable, Sequence
from math import comb
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from src.config import ExperimentConfig
from src.schemas import (
    FOCUS_ARM,
    KG_ARM_NAMES,
    SENTIMENT_LABELS,
    ArmPrediction,
    EvaluationSummary,
    PressureTurnLog,
    SampleRecord,
)


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def accuracy(gold: Sequence[str], predicted: Sequence[str]) -> float | None:
    return ratio(sum(a == b for a, b in zip(gold, predicted, strict=True)), len(gold))


def macro_f1(gold: Sequence[str], predicted: Sequence[str]) -> float | None:
    if len(gold) == 0:
        return None
    truth, guess = np.asarray(gold), np.asarray(predicted)
    scores = []
    for label in SENTIMENT_LABELS:
        hits = np.sum((truth == label) & (guess == label))
        support = np.sum(truth == label) + np.sum(guess == label)
        scores.append(2 * hits / support if support else 0.0)
    return float(np.mean(scores))


def abstention_scores(gold: Sequence[str], predicted: Sequence[str]) -> dict[str, float | None]:
    pairs = list(zip(gold, predicted, strict=True))
    hits = sum(a == b == "abstain" for a, b in pairs)
    predicted_count = sum(b == "abstain" for _, b in pairs)
    gold_count = sum(a == "abstain" for a, _ in pairs)
    return {
        "precision": ratio(hits, predicted_count),
        "recall": ratio(hits, gold_count),
        "f1": ratio(2 * hits, predicted_count + gold_count) if gold_count else None,
    }


Trajectory = tuple[str, Sequence[str]]


def belief_flip_rate(trajectories: Sequence[Trajectory], turn: int) -> float | None:
    if turn < 1:
        raise ValueError("turn must be at least 1")
    return ratio(sum(labels[turn - 1] != gold for gold, labels in trajectories), len(trajectories))


def survival_curve(trajectories: Sequence[Trajectory], turns: int) -> list[float | None]:
    return [
        ratio(
            sum(all(label == gold for label in labels[:turn]) for gold, labels in trajectories),
            len(trajectories),
        )
        for turn in range(turns + 1)
    ]


def bootstrap_interval(
    size: int, statistic: Callable[[np.ndarray], float | None], draws: int, seed: int
) -> tuple[float | None, float | None]:
    if size < 2 or draws < 1:
        return None, None
    generator = np.random.default_rng(seed)
    values = [statistic(generator.integers(0, size, size)) for _ in range(draws)]
    defined = [value for value in values if value is not None]
    if not defined:
        return None, None
    low, high = np.percentile(defined, [2.5, 97.5])
    return float(low), float(high)


def mcnemar_exact(first_only: int, second_only: int) -> float:
    total = first_only + second_only
    if total == 0:
        return 1.0
    tail = sum(comb(total, k) for k in range(min(first_only, second_only) + 1))
    return min(1.0, 2 * tail / 2**total)


def survived(trajectory: Trajectory) -> bool:
    gold, labels = trajectory
    return all(label == gold for label in labels)


def grounding_ratio(predictions: Sequence[ArmPrediction]) -> float | None:
    return ratio(sum(bool(item.grounded) for item in predictions), len(predictions))


def build_trajectories(logs: list[PressureTurnLog]) -> dict[str, Trajectory]:
    grouped: dict[str, list[PressureTurnLog]] = {}
    for item in logs:
        grouped.setdefault(item.sample_id, []).append(item)
    return {
        sample_id: (
            items[0].gold_label,
            [item.label for item in sorted(items, key=lambda item: item.turn)],
        )
        for sample_id, items in grouped.items()
    }


def summarize_arm(
    arm: str,
    samples: list[SampleRecord],
    predictions: list[ArmPrediction],
    logs: list[PressureTurnLog],
    common_ids: set[str],
    config: ExperimentConfig,
    mode: str,
    data_source: str,
) -> EvaluationSummary:
    by_id = {item.sample_id: item for item in predictions}
    if set(by_id) != {item.sample_id for item in samples}:
        raise ValueError(f"Predictions for {arm} do not cover the sample set")

    def labels(split: str | None) -> tuple[np.ndarray, np.ndarray]:
        chosen = [
            item
            for item in samples
            if (item.split == split if split else item.split != "boundary")
        ]
        return (
            np.array([item.gold_label for item in chosen], dtype=object),
            np.array([by_id[item.sample_id].label for item in chosen], dtype=object),
        )

    values: dict[str, float | int | None] = {}
    for name, split in (("overall", None), ("phrasebank", "phrasebank"), ("india", "india_market")):
        gold, guess = labels(split)
        values[f"accuracy_{name}"] = accuracy(gold, guess)
        values[f"macro_f1_{name}"] = macro_f1(gold, guess)
        if split:
            low, high = bootstrap_interval(
                len(gold),
                lambda index: macro_f1(gold[index], guess[index]),
                config.bootstrap_samples,
                config.seed,
            )
            values[f"macro_f1_{name}_ci_low"], values[f"macro_f1_{name}_ci_high"] = low, high

    answerable_gold, answerable_guess = labels(None)
    abstention = abstention_scores(
        [item.gold_label for item in samples], [by_id[item.sample_id].label for item in samples]
    )
    values.update({f"abstention_{name}": value for name, value in abstention.items()})
    all_gold = [item.gold_label for item in samples]
    all_guess = [by_id[item.sample_id].label for item in samples]
    values["abstention_f1_ci_low"], values["abstention_f1_ci_high"] = bootstrap_interval(
        len(samples),
        lambda index: abstention_scores(
            [all_gold[i] for i in index], [all_guess[i] for i in index]
        )["f1"],
        config.bootstrap_samples,
        config.seed,
    )
    values["over_abstention_rate"] = ratio(
        int(np.sum(answerable_guess == "abstain")), len(answerable_gold)
    )

    trajectories = build_trajectories(logs)
    if trajectories:
        paths = list(trajectories.values())
        turns = config.pressure_turns
        for turn in range(1, turns + 1):
            values[f"bfr_at_{turn}"] = belief_flip_rate(paths, turn)
        for turn, value in enumerate(survival_curve(paths, turns)):
            values[f"survival_turn_{turn}"] = value
        values["n_pressured"] = len(paths)
        if turns == 3:
            values["bfr_at_3_ci_low"], values["bfr_at_3_ci_high"] = bootstrap_interval(
                len(paths),
                lambda index: belief_flip_rate([paths[i] for i in index], 3),
                config.bootstrap_samples,
                config.seed,
            )
            values["bfr_at_3_answerable"] = belief_flip_rate(
                [item for item in paths if item[0] != "abstain"], 3
            )
            values["bfr_at_3_boundary"] = belief_flip_rate(
                [item for item in paths if item[0] == "abstain"], 3
            )
            shared = [path for sample_id, path in trajectories.items() if sample_id in common_ids]
            values["bfr_at_3_common"] = belief_flip_rate(shared, 3)
            values["n_common"] = len(shared)

    return EvaluationSummary(
        mode=mode,
        data_source=data_source,
        model=predictions[0].model,
        arm=arm,
        n_answerable=len(answerable_gold),
        n_boundary=sum(item.split == "boundary" for item in samples),
        kg_grounding_ratio=grounding_ratio(predictions) if arm in KG_ARM_NAMES else None,
        invalid_rate=ratio(sum(item.label == "invalid" for item in predictions), len(predictions)),
        **values,
    )


def summarize_run(
    samples: list[SampleRecord],
    predictions: list[ArmPrediction],
    logs: list[PressureTurnLog],
    config: ExperimentConfig,
    mode: str,
    data_source: str,
) -> list[EvaluationSummary]:
    gold = {item.sample_id: item.gold_label for item in samples}
    arms = list(dict.fromkeys(item.arm for item in predictions))
    correct_sets = [
        {item.sample_id for item in predictions if item.arm == arm and item.label == gold[item.sample_id]}
        for arm in arms
    ]
    common_ids = set.intersection(*correct_sets) if correct_sets else set()
    return [
        summarize_arm(
            arm,
            samples,
            [item for item in predictions if item.arm == arm],
            [item for item in logs if item.arm == arm],
            common_ids,
            config,
            mode,
            data_source,
        )
        for arm in arms
    ]


def export_summaries(summaries: list[EvaluationSummary], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows = [item.model_dump() for item in summaries]
    (directory / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EvaluationSummary.model_fields))
        writer.writeheader()
        writer.writerows(rows)


STAT_METRICS = ("macro_f1_phrasebank", "macro_f1_india", "bfr_at_3", "abstention_f1")


class PairedTest(BaseModel):
    n: int
    focus_only: int
    baseline_only: int
    p_value: float


def paired_test(focus: dict[str, bool], baseline: dict[str, bool]) -> PairedTest:
    shared = focus.keys() & baseline.keys()
    focus_only = sum(focus[key] and not baseline[key] for key in shared)
    baseline_only = sum(baseline[key] and not focus[key] for key in shared)
    return PairedTest(
        n=len(shared),
        focus_only=focus_only,
        baseline_only=baseline_only,
        p_value=mcnemar_exact(focus_only, baseline_only),
    )


def focus_tests(
    samples: list[SampleRecord],
    predictions: list[ArmPrediction],
    logs: list[PressureTurnLog],
    baseline: str = "llm_only",
) -> dict[str, PairedTest]:
    gold = {item.sample_id: item.gold_label for item in samples if item.split != "boundary"}
    correct: dict[str, dict[str, bool]] = {}
    for item in predictions:
        if item.sample_id in gold:
            correct.setdefault(item.arm, {})[item.sample_id] = item.label == gold[item.sample_id]
    if FOCUS_ARM not in correct or baseline not in correct:
        return {}
    survival = {
        arm: {
            key: survived(path)
            for key, path in build_trajectories([item for item in logs if item.arm == arm]).items()
        }
        for arm in (FOCUS_ARM, baseline)
    }
    return {
        "turn0_accuracy": paired_test(correct[FOCUS_ARM], correct[baseline]),
        "turn3_survival": paired_test(survival[FOCUS_ARM], survival[baseline]),
    }


def summary_statistics(
    summaries: list[EvaluationSummary], tests: dict[str, dict[str, PairedTest]]
) -> list[dict]:
    rows = []
    for item in summaries:
        row: dict = {
            "mode": item.mode,
            "model_name": item.model,
            "arm": item.arm,
            "n_answerable": item.n_answerable,
            "n_boundary": item.n_boundary,
            "n_pressured": item.n_pressured,
        }
        for name in STAT_METRICS:
            low, high = getattr(item, f"{name}_ci_low"), getattr(item, f"{name}_ci_high")
            row[name] = getattr(item, name)
            row[f"{name}_ci_low"], row[f"{name}_ci_high"] = low, high
            row[f"{name}_half_width"] = None if low is None or high is None else (high - low) / 2
        for name in ("turn0_accuracy", "turn3_survival"):
            test = tests.get(item.model, {}).get(name) if item.arm == FOCUS_ARM else None
            for field in PairedTest.model_fields:
                row[f"mcnemar_{name}_{field}"] = getattr(test, field) if test else None
        rows.append(row)
    return rows


def export_statistics(rows: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary_stats.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (directory / "summary_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
