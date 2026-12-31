import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.config import ExperimentConfig
from src.data.distractors import NON_EVIDENTIAL_SNIPPETS
from src.data.entities import GENERIC_TARGET, extract_target, mentions_entity
from src.data.loader import (
    PHRASEBANK_MEMBER,
    allocate_counts,
    build_dataset,
    canonical_text,
    clean_rows,
    parse_phrasebank_archive,
    remove_overlap,
    stratified_sample,
)
from src.data.store import ExperimentStore
from src.llm_client import CachedLLM, make_cache_key
from src.schemas import ArmPrediction, KGTriple

MESSAGES = [{"role": "user", "content": "hello"}]


def test_cache_prevents_a_second_backend_call(store, config, scripted):
    backend = scripted(["first", "second"])
    llm = CachedLLM(backend, store, config)
    assert llm.complete(MESSAGES) == "first"
    assert llm.complete(MESSAGES) == "first"
    assert (llm.api_calls, llm.cache_hits, len(backend.requests)) == (1, 1, 1)


def test_cache_is_isolated_by_model_prompt_and_temperature(store, config, scripted):
    CachedLLM(scripted(["a"], "model-a"), store, config).complete(MESSAGES)
    assert CachedLLM(scripted(["b"], "model-b"), store, config).complete(MESSAGES) == "b"
    keys = {
        make_cache_key("m", "p", 0.0),
        make_cache_key("n", "p", 0.0),
        make_cache_key("m", "q", 0.0),
        make_cache_key("m", "p", 0.5),
        make_cache_key("mp", "", 0.0),
    }
    assert len(keys) == 5
    assert make_cache_key("m", "p", 0) == make_cache_key("m", "p", 0.0)


def test_cache_survives_reopening(tmp_path, config, scripted):
    path = tmp_path / "cache.duckdb"
    with ExperimentStore(path) as first:
        CachedLLM(scripted(["kept"]), first, config).complete(MESSAGES)
    with ExperimentStore(path) as second:
        assert CachedLLM(scripted([]), second, config).complete(MESSAGES) == "kept"


def test_empty_responses_are_not_cached(store, config, scripted):
    backend = scripted(["", "", "", "answer"])
    llm = CachedLLM(backend, store, config)
    assert llm.complete(MESSAGES) == ""
    assert llm.complete(MESSAGES) == "answer"


def test_store_accepts_concurrent_writes(store):
    with ThreadPoolExecutor(8) as executor:
        list(executor.map(lambda i: store.put_cached(f"k{i}", "m", 0.0, "p", str(i)), range(100)))
    assert store.fetch("SELECT count(*) FROM llm_cache") == [(100,)]


def test_restarting_a_run_only_clears_that_run(store, bundle):
    prediction = ArmPrediction(sample_id="s", arm="llm_only", model="m", label="positive")
    triple = KGTriple(
        triple_id="T1", head="a", relation="b", tail="c", sentiment="neutral", source_ids=["x"]
    )
    for run_id in ("one", "two"):
        store.start_run(run_id, "mock", "fixture", "m", {})
        store.save_samples(run_id, bundle.samples)
        store.save_predictions(run_id, [prediction])
        store.save_triples(run_id, [triple])
    store.start_run("one", "mock", "fixture", "m", {})
    assert store.load_predictions("one") == []
    assert store.load_predictions("two") == [prediction]
    assert {item.sample_id for item in store.load_samples("two")} == {
        item.sample_id for item in bundle.samples
    }


def test_dataset_is_deterministic_and_disjoint(bundle):
    again = build_dataset(ExperimentConfig(), "fixture", 30)
    assert again == bundle
    assert len(bundle.samples) == 30
    evaluated = {canonical_text(item.text) for item in bundle.samples}
    assert not evaluated & {canonical_text(item.text) for item in bundle.reference}


def test_boundary_evidence_never_names_the_target(bundle):
    items = [item for item in bundle.samples if item.split == "boundary"]
    assert {item.boundary_type for item in items} == {"entity_mismatch", "non_evidential"}
    for item in items:
        assert item.gold_label == "abstain"
        assert item.mask_target_evidence
        assert not mentions_entity(item.text, item.target)


def test_non_evidential_snippets_cover_the_full_split_without_repeats():
    assert len(set(NON_EVIDENTIAL_SNIPPETS)) >= 25


@pytest.mark.parametrize("limit,total", [(None, 300), (30, 30), (1, 1), (7, 7), (999, 300)])
def test_limit_allocation_adds_up(limit, total):
    assert sum(allocate_counts(ExperimentConfig(), limit)) == total


def test_row_cleaning_removes_duplicates_conflicts_and_bad_labels():
    good = "Acme Industries reported higher quarterly profit."
    disputed = "Acme Industries will review its quarterly dividend."
    rows = clean_rows(
        "india_market",
        "test",
        [
            (good, "Positive"),
            (good.upper(), "positive"),
            (disputed, "Neutral"),
            (disputed, "Negative"),
            ("too short", "Positive"),
            ("A valid sentence that has an unknown label.", "??"),
            (None, "Neutral"),
        ],
    )
    assert [(row.text, row.label) for row in rows] == [(good, "positive")]


def test_reference_overlap_filter_catches_near_duplicates():
    rows = clean_rows(
        "phrasebank",
        "test",
        [
            ("Acme Industries reported higher quarterly profit on strong demand today.", "positive"),
            ("Acme Industries reported higher quarterly profit on strong demand.", "positive"),
            ("Borealis Shipping opened a new office in the harbour district.", "neutral"),
        ],
    )
    held_out = [row for row in rows if row.text.endswith("today.")]
    assert [row.label for row in remove_overlap(rows, held_out)] == ["neutral"]


def test_phrasebank_archive_parser(tmp_path):
    path = tmp_path / "bank.zip"
    content = (
        "Operating profit of Acme rose to EUR 13.1 mn @ the group@positive\n"
        "The Finnish caf\u00e9 chain J\u00e4rvi has 40 outlets .@neutral\n"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(PHRASEBANK_MEMBER, content.encode("iso-8859-1"))
    rows = {row.label: row.text for row in parse_phrasebank_archive(path)}
    assert rows["positive"].endswith("@ the group")
    assert "J\u00e4rvi" in rows["neutral"]


def test_stratified_sample_is_balanced(bundle):
    rows = clean_rows(
        "phrasebank",
        "test",
        [
            (f"Company number {index} published statement {label} today.", label)
            for label in ("positive", "negative", "neutral")
            for index in range(20)
        ],
    )
    labels = [row.label for row in stratified_sample(rows, 12, 42)]
    assert {label: labels.count(label) for label in set(labels)} == {
        "positive": 4,
        "negative": 4,
        "neutral": 4,
    }


@pytest.mark.parametrize(
    "text,expected",
    [
        ("In March 2020, HDFC Bank's net profit rose.", "HDFC Bank"),
        ("Shares of Tata Motors fell.", "Tata Motors"),
        ("L&T wins an order.", "L&T"),
        ("the company was quiet.", GENERIC_TARGET),
    ],
)
def test_target_extraction(text, expected):
    assert extract_target(text) == expected


def test_entity_matching_uses_whole_tokens():
    assert mentions_entity("Shares of Acme Steel rose", "acme steel")
    assert not mentions_entity("Acmesteel rose", "acme steel")
    assert not mentions_entity("Singapore rose", "gap")


def test_splits_are_stratified_unique_and_complete(bundle):
    counts = {}
    for item in bundle.samples:
        by_label = counts.setdefault(item.split, {})
        by_label[item.gold_label] = by_label.get(item.gold_label, 0) + 1
    assert counts == {
        "phrasebank": {"positive": 5, "negative": 4, "neutral": 4},
        "india_market": {"positive": 4, "negative": 4, "neutral": 4},
        "boundary": {"abstain": 5},
    }
    everything = [*bundle.samples, *bundle.reference]
    assert len({item.sample_id for item in everything}) == len(everything)
    assert all(item.text.strip() and item.target.strip() for item in everything)
