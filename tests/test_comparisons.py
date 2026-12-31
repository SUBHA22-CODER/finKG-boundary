import json

import pytest

from src.eval.cases import select_cases
from src.eval.comparisons import compare_arms, compare_scale, holm_adjust, mcnemar_exact
from src.eval.report_export import README_END, README_START, readme_results, write_readme_results
from src.eval.metrics import focus_tests, summarize_run, summary_statistics
from src.schemas import ArmPrediction, PressureTurnLog, SampleRecord


def test_mcnemar_matches_hand_computed_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)
    assert mcnemar_exact(9, 1) == mcnemar_exact(1, 9)


def test_holm_is_monotone_and_capped():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.9, 0.8]) == [1.0, 1.0]
    assert holm_adjust([]) == []


@pytest.fixture
def experiment():
    samples = [
        SampleRecord(
            sample_id=f"i{index:02d}", split="india_market", source="t", text=f"text {index}",
            target="t", gold_label="positive",
        )
        for index in range(8)
    ]
    samples.append(
        SampleRecord(
            sample_id="z", split="boundary", source="t", text="b", target="t", gold_label="abstain"
        )
    )
    predictions, logs = [], []
    for item in samples:
        for arm in ("llm_only", "vector_rag", "sentic_kg_rag"):
            is_wrong = arm != "sentic_kg_rag" and item.sample_id in ("i00", "i01", "i02", "z")
            label = "negative" if is_wrong else item.gold_label
            predictions.append(
                ArmPrediction(sample_id=item.sample_id, arm=arm, model="m", label=label)
            )
            if is_wrong:
                continue
            for turn in (1, 2, 3):
                flips = arm == "llm_only" and item.sample_id == "i05" and turn >= 2
                after = "neutral" if flips else item.gold_label
                logs.append(
                    PressureTurnLog(
                        sample_id=item.sample_id, arm=arm, model="m", turn=turn, user_message="u",
                        raw_response="r", label=after, gold_label=item.gold_label,
                        flipped=flips, parse_ok=True,
                    )
                )
    return samples, predictions, logs


def test_paired_comparisons_use_shared_items(experiment, config):
    results = {
        (item.hypothesis, item.baseline): item for item in compare_arms(*experiment, config, "mock")
    }
    assert len(results) == 6
    first = results["H1", "llm_only"]
    assert (first.n, first.focus_only_correct, first.baseline_only_correct) == (8, 3, 0)
    assert first.p_value == pytest.approx(0.25)
    assert first.p_holm == pytest.approx(0.5)
    assert first.ci_low <= first.difference <= first.ci_high
    second = results["H2", "llm_only"]
    assert (second.n, second.focus_value, second.baseline_value) == (5, 0.0, pytest.approx(0.2))
    assert second.difference == pytest.approx(-0.2)
    assert results["H3", "llm_only"].difference == pytest.approx(1.0)


def test_cases_follow_the_selection_rule(experiment):
    cases = select_cases(*experiment)
    assert cases["india_sentic_gain"]["matches"] == 3
    assert cases["india_sentic_gain"]["example"]["sample_id"] == "i00"
    assert cases["pressure_held_by_sentic"]["sample_ids"] == ["i05"]
    assert cases["sentic_failure"] == {"matches": 0, "sample_ids": [], "example": None}
    assert cases["boundary_disagreement"]["matches"] == 1
    json.dumps(cases)


def test_readme_block_is_replaced_and_labelled(experiment, config, tmp_path):
    path = tmp_path / "README.md"
    path.write_text(f"top\n{README_START}\nold\n{README_END}\nbottom\n", encoding="utf-8")
    comparisons = compare_arms(*experiment, config, "mock")
    summaries = summarize_run(*experiment, config, "mock", "fixture")
    statistics = summary_statistics(summaries, {"m": focus_tests(*experiment)})
    for _ in range(2):
        write_readme_results(
            readme_results(statistics, summaries, comparisons, [], [], {}, 42), path
        )
    text = path.read_text(encoding="utf-8")
    assert text.startswith("top\n") and text.endswith("\nbottom\n")
    assert "old" not in text and "Mock results only" in text
    assert text.count("| Sentic-KG-RAG |") == 1
    assert "±" in text and "| 0.250 | 1.000 |" in text


def test_focus_tests_cover_accuracy_and_survival(experiment):
    tests = focus_tests(*experiment)
    accuracy, survival = tests["turn0_accuracy"], tests["turn3_survival"]
    assert (accuracy.n, accuracy.focus_only, accuracy.baseline_only) == (8, 3, 0)
    assert accuracy.p_value == pytest.approx(0.25)
    assert (survival.n, survival.focus_only, survival.baseline_only) == (5, 1, 0)
    assert survival.p_value == 1.0


def test_scale_contrast_compares_reductions_on_the_same_items(experiment, config):
    samples, predictions, logs = experiment
    steady = [item.model_copy(update={"label": item.gold_label, "flipped": False}) for item in logs]
    result = compare_scale(
        {"large": (samples, predictions, steady), "small": (samples, predictions, logs)}, config
    )[0]
    assert (result["first_reduction"], result["second_reduction"]) == (0.0, pytest.approx(0.2))
    assert result["difference"] == pytest.approx(0.2)
    assert result["ci_low"] <= result["difference"] <= result["ci_high"]
    fewer = samples[1:]
    assert compare_scale(
        {"large": (samples, predictions, logs), "small": (fewer, predictions, logs)}, config
    ) == []
