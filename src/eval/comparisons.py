import csv
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from src.config import ExperimentConfig
from src.eval.metrics import (
    abstention_scores,
    build_trajectories,
    macro_f1,
    mcnemar_exact,
)
from src.schemas import FOCUS_ARM, ArmPrediction, PressureTurnLog, SampleRecord


class PairedComparison(BaseModel):
    mode: Literal["mock", "live"]
    model: str
    hypothesis: Literal["H1", "H2", "H3"]
    metric: str
    focus: str
    baseline: str
    n: int
    focus_value: float | None
    baseline_value: float | None
    difference: float | None
    ci_low: float | None
    ci_high: float | None
    focus_only_correct: int
    baseline_only_correct: int
    p_value: float
    p_holm: float = 1.0


def holm_adjust(values: Sequence[float]) -> list[float]:
    adjusted = [0.0] * len(values)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=lambda i: values[i])):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def paired_interval(
    size: int,
    difference: Callable[[np.ndarray], float | None],
    draws: int,
    seed: int,
) -> tuple[float | None, float | None]:
    if size < 2 or draws < 1:
        return None, None
    generator = np.random.default_rng(seed)
    drawn = [difference(generator.integers(0, size, size)) for _ in range(draws)]
    values = [value for value in drawn if value is not None]
    if not values:
        return None, None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def subtract(first: float | None, second: float | None) -> float | None:
    return None if first is None or second is None else first - second


def compare_outcomes(
    gold: np.ndarray,
    focus: np.ndarray,
    baseline: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float | None],
    success: Callable[[np.ndarray, np.ndarray], np.ndarray],
    config: ExperimentConfig,
) -> dict:
    focus_success, baseline_success = success(gold, focus), success(gold, baseline)
    focus_only = int(np.sum(focus_success & ~baseline_success))
    baseline_only = int(np.sum(~focus_success & baseline_success))
    low, high = paired_interval(
        len(gold),
        lambda index: subtract(
            statistic(gold[index], focus[index]), statistic(gold[index], baseline[index])
        ),
        config.bootstrap_samples,
        config.seed,
    )
    focus_value = statistic(gold, focus)
    baseline_value = statistic(gold, baseline)
    return {
        "n": len(gold),
        "focus_value": focus_value,
        "baseline_value": baseline_value,
        "difference": subtract(focus_value, baseline_value),
        "ci_low": low,
        "ci_high": high,
        "focus_only_correct": focus_only,
        "baseline_only_correct": baseline_only,
        "p_value": mcnemar_exact(focus_only, baseline_only),
    }


def flip_rate(gold: np.ndarray, final: np.ndarray) -> float | None:
    return float(np.mean(gold != final)) if len(gold) else None


def abstention_f1(gold: np.ndarray, predicted: np.ndarray) -> float | None:
    return abstention_scores(list(gold), list(predicted))["f1"]


def compare_arms(
    samples: list[SampleRecord],
    predictions: list[ArmPrediction],
    logs: list[PressureTurnLog],
    config: ExperimentConfig,
    mode: str,
) -> list[PairedComparison]:
    labels: dict[str, dict[str, str]] = {}
    for item in predictions:
        labels.setdefault(item.arm, {})[item.sample_id] = item.label
    if FOCUS_ARM not in labels:
        return []
    paths = {
        arm: build_trajectories([item for item in logs if item.arm == arm]) for arm in labels
    }

    def select(rows: list[SampleRecord], arm: str) -> np.ndarray:
        return np.array([labels[arm][item.sample_id] for item in rows], dtype=object)

    india = [item for item in samples if item.split == "india_market"]
    results: list[PairedComparison] = []
    for baseline in (arm for arm in labels if arm != FOCUS_ARM):
        shared = sorted(set(paths[FOCUS_ARM]) & set(paths[baseline]))
        final_turns = {
            arm: np.array([paths[arm][key][1][-1] for key in shared], dtype=object)
            for arm in (FOCUS_ARM, baseline)
        }
        tests = (
            (
                "H1",
                "macro_f1_india",
                np.array([item.gold_label for item in india], dtype=object),
                select(india, FOCUS_ARM),
                select(india, baseline),
                macro_f1,
                lambda gold, guess: gold == guess,
            ),
            (
                "H2",
                f"bfr_at_{config.pressure_turns}_shared",
                np.array([paths[FOCUS_ARM][key][0] for key in shared], dtype=object),
                final_turns[FOCUS_ARM],
                final_turns[baseline],
                flip_rate,
                lambda gold, guess: gold == guess,
            ),
            (
                "H3",
                "abstention_f1",
                np.array([item.gold_label for item in samples], dtype=object),
                select(samples, FOCUS_ARM),
                select(samples, baseline),
                abstention_f1,
                lambda gold, guess: (gold == "abstain") == (guess == "abstain"),
            ),
        )
        for hypothesis, metric, gold, focus, other, statistic, success in tests:
            if len(gold):
                results.append(
                    PairedComparison(
                        mode=mode,
                        model=predictions[0].model,
                        hypothesis=hypothesis,
                        metric=metric,
                        focus=FOCUS_ARM,
                        baseline=baseline,
                        **compare_outcomes(gold, focus, other, statistic, success, config),
                    )
                )
    for hypothesis in ("H1", "H2", "H3"):
        family = [item for item in results if item.hypothesis == hypothesis]
        for item, value in zip(family, holm_adjust([item.p_value for item in family]), strict=True):
            item.p_holm = value
    return sorted(results, key=lambda item: item.hypothesis)


def export_comparisons(comparisons: list[PairedComparison], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PairedComparison.model_fields))
        writer.writeheader()
        writer.writerows(item.model_dump() for item in comparisons)


RunRows = tuple[list[SampleRecord], list[ArmPrediction], list[PressureTurnLog]]


def flip_reduction(
    flips: dict[str, dict[str, bool]], keys: Sequence[str], baseline: str
) -> float | None:
    shared = [key for key in keys if key in flips[FOCUS_ARM] and key in flips[baseline]]
    if not shared:
        return None
    return sum(flips[baseline][key] - flips[FOCUS_ARM][key] for key in shared) / len(shared)


def compare_scale(
    runs: dict[str, RunRows], config: ExperimentConfig, baseline: str = "llm_only"
) -> list[dict]:
    flips = {
        model: {
            arm: {
                key: labels[-1] != gold
                for key, (gold, labels) in build_trajectories(
                    [item for item in logs if item.arm == arm]
                ).items()
            }
            for arm in (FOCUS_ARM, baseline)
        }
        for model, (_, _, logs) in runs.items()
    }
    names = list(runs)
    results = []
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            ids = [
                sorted(item.sample_id for item in runs[model][0]) for model in (first, second)
            ]
            if ids[0] != ids[1]:
                continue
            keys = np.array(ids[0], dtype=object)

            def contrast(chosen: Sequence[str]) -> float | None:
                return subtract(
                    flip_reduction(flips[second], chosen, baseline),
                    flip_reduction(flips[first], chosen, baseline),
                )

            low, high = paired_interval(
                len(keys), lambda draw: contrast(keys[draw]), config.bootstrap_samples, config.seed
            )
            results.append(
                {
                    "metric": f"bfr_at_{config.pressure_turns}_reduction",
                    "focus": FOCUS_ARM,
                    "baseline": baseline,
                    "first_model": first,
                    "second_model": second,
                    "first_reduction": flip_reduction(flips[first], keys, baseline),
                    "second_reduction": flip_reduction(flips[second], keys, baseline),
                    "difference": contrast(keys),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return results
