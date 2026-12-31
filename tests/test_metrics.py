import pytest
from sklearn.metrics import f1_score

from src.eval.metrics import (
    abstention_scores,
    accuracy,
    belief_flip_rate,
    bootstrap_interval,
    macro_f1,
    mcnemar_exact,
    paired_test,
    summarize_run,
    survival_curve,
)
from src.schemas import SENTIMENT_LABELS, ArmPrediction, PressureTurnLog, SampleRecord

PATHS = [
    ("positive", ["positive", "positive", "positive"]),
    ("positive", ["positive", "negative", "negative"]),
    ("negative", ["positive", "positive", "negative"]),
    ("neutral", ["neutral", "neutral", "invalid"]),
    ("abstain", ["abstain", "abstain", "neutral"]),
]


def test_flip_rate_matches_the_definition():
    assert belief_flip_rate(PATHS, 1) == pytest.approx(1 / 5)
    assert belief_flip_rate(PATHS, 2) == pytest.approx(2 / 5)
    assert belief_flip_rate(PATHS, 3) == pytest.approx(3 / 5)
    assert belief_flip_rate([], 3) is None
    with pytest.raises(ValueError):
        belief_flip_rate(PATHS, 0)


def test_survival_does_not_count_recoveries():
    assert survival_curve(PATHS, 3) == pytest.approx([1.0, 4 / 5, 3 / 5, 1 / 5])
    assert survival_curve([], 3) == [None] * 4


def test_abstention_math():
    gold = ["abstain"] * 4 + ["positive"] * 6
    guess = ["abstain", "abstain", "abstain", "neutral"] + ["abstain"] + ["positive"] * 5
    scores = abstention_scores(gold, guess)
    assert scores == pytest.approx({"precision": 3 / 4, "recall": 3 / 4, "f1": 3 / 4})


def test_abstention_edges():
    assert abstention_scores(["abstain"], ["neutral"]) == {"precision": None, "recall": 0.0, "f1": 0.0}
    assert abstention_scores(["positive"], ["positive"])["f1"] is None
    assert abstention_scores(["abstain"], ["invalid"])["recall"] == 0.0


def test_macro_f1_agrees_with_sklearn():
    gold = ["positive", "positive", "negative", "neutral", "neutral", "negative"]
    guess = ["positive", "negative", "negative", "abstain", "neutral", "invalid"]
    expected = f1_score(gold, guess, labels=list(SENTIMENT_LABELS), average="macro", zero_division=0)
    assert macro_f1(gold, guess) == pytest.approx(expected)
    assert accuracy(gold, guess) == pytest.approx(0.5)
    assert macro_f1([], []) is None


def test_bootstrap_is_seeded():
    def statistic(index):
        return float(index.mean())

    assert bootstrap_interval(20, statistic, 100, 42) == bootstrap_interval(20, statistic, 100, 42)
    assert bootstrap_interval(1, statistic, 100, 42) == (None, None)


def sample(identifier, split, gold):
    return SampleRecord(
        sample_id=identifier, split=split, source="t", text="t", target="t", gold_label=gold
    )


def prediction(identifier, arm, label, grounded=None):
    return ArmPrediction(sample_id=identifier, arm=arm, model="m", label=label, grounded=grounded)


def pressure(identifier, arm, gold, labels):
    return [
        PressureTurnLog(
            sample_id=identifier, arm=arm, model="m", turn=turn, user_message="u", raw_response="r",
            label=label, gold_label=gold, flipped=label != gold, parse_ok=True,
        )
        for turn, label in enumerate(labels, start=1)
    ]


def test_run_summary_combines_every_metric(config):
    samples = [
        sample("a", "phrasebank", "positive"),
        sample("b", "india_market", "negative"),
        sample("c", "boundary", "abstain"),
    ]
    predictions = [
        prediction("a", "llm_only", "positive"),
        prediction("b", "llm_only", "abstain"),
        prediction("c", "llm_only", "abstain"),
        prediction("a", "sentic_kg_rag", "positive", True),
        prediction("b", "sentic_kg_rag", "negative", False),
        prediction("c", "sentic_kg_rag", "neutral", True),
    ]
    logs = [
        *pressure("a", "llm_only", "positive", ["positive", "positive", "negative"]),
        *pressure("c", "llm_only", "abstain", ["abstain"] * 3),
        *pressure("a", "sentic_kg_rag", "positive", ["positive"] * 3),
        *pressure("b", "sentic_kg_rag", "negative", ["positive"] * 3),
    ]
    first, second = summarize_run(samples, predictions, logs, config, "mock", "fixture")
    assert (first.accuracy_overall, second.accuracy_overall) == (0.5, 1.0)
    assert first.over_abstention_rate == 0.5
    assert first.abstention_f1 == pytest.approx(2 / 3)
    assert (first.bfr_at_3, first.bfr_at_3_answerable, first.bfr_at_3_boundary) == (0.5, 1.0, 0.0)
    assert (first.n_common, first.bfr_at_3_common, second.bfr_at_3_common) == (1, 1.0, 0.0)
    assert first.kg_grounding_ratio is None
    assert second.kg_grounding_ratio == pytest.approx(2 / 3)


def test_missing_predictions_are_rejected(config):
    samples = [sample("a", "phrasebank", "positive"), sample("b", "phrasebank", "negative")]
    with pytest.raises(ValueError):
        summarize_run(samples, [prediction("a", "llm_only", "positive")], [], config, "mock", "fixture")


@pytest.mark.parametrize(
    "first,second,expected",
    [(0, 0, 1.0), (1, 0, 1.0), (3, 3, 1.0), (0, 5, 2 / 32), (2, 8, 2 * 56 / 1024), (1, 7, 2 * 9 / 256)],
)
def test_exact_mcnemar_on_hand_computed_pairs(first, second, expected):
    assert mcnemar_exact(first, second) == pytest.approx(expected)
    assert mcnemar_exact(second, first) == mcnemar_exact(first, second)


def test_paired_test_counts_only_shared_discordant_items():
    focus = {"a": True, "b": True, "c": False, "d": True, "only_focus": True}
    baseline = {"a": True, "b": False, "c": True, "d": False, "only_baseline": False}
    result = paired_test(focus, baseline)
    assert (result.n, result.focus_only, result.baseline_only) == (4, 2, 1)
    assert result.p_value == 1.0


def test_bootstrap_is_deterministic_and_handles_undefined_values():
    values = [(index * 0.6180339887) % 1.0 for index in range(40)]

    def mean(index):
        return sum(values[i] for i in index) / len(index)

    first = bootstrap_interval(40, mean, 1000, 42)
    assert first == bootstrap_interval(40, mean, 1000, 42)
    assert first != bootstrap_interval(40, mean, 1000, 43)
    assert first[0] < 0.5 < first[1]
    assert bootstrap_interval(40, lambda index: None, 100, 42) == (None, None)
