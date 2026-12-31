import pytest

from src.config import ExperimentConfig
from src.data import loader
from src.data.entities import mentions_entity, word_tokens
from src.data.loader import (
    NEAR_DUPLICATE_JACCARD,
    build_dataset,
    canonical_text,
    clean_rows,
)
from src.llm_client import CachedLLM
from src.mock_backend import MockBackend
from src.retrieval.kg_builder import build_graph, build_triples
from src.retrieval.kg_retriever import KGRetriever
from src.retrieval.vector_index import VectorIndex
from src.schemas import SENTIMENT_LABELS


def jaccard(first, second):
    left, right = set(word_tokens(first)), set(word_tokens(second))
    return len(left & right) / max(len(left | right), 1)


@pytest.fixture
def retrieval(bundle, embedder, enricher, store, config):
    triples, _ = build_triples(
        bundle.reference, embedder, CachedLLM(MockBackend(), store, config), config
    )
    return (
        VectorIndex(bundle.reference, embedder),
        KGRetriever(build_graph(triples, enricher), embedder),
    )


def test_no_sample_retrieves_itself_from_either_index(bundle, retrieval):
    index, retriever = retrieval
    source_text = {item.sample_id: canonical_text(item.text) for item in bundle.reference}
    for sample in bundle.samples:
        own_text = canonical_text(sample.text)
        examples = index.search(sample, len(bundle.reference))
        triples = retriever.retrieve(sample, 50, 2)
        assert examples and triples
        assert sample.sample_id not in {item.sample_id for item in examples}
        assert own_text not in {canonical_text(item.text) for item in examples}
        sources = {source for item in triples for source in item.source_ids}
        assert sample.sample_id not in sources
        assert own_text not in {source_text[source] for source in sources}
        if sample.mask_target_evidence:
            assert not any(mentions_entity(item.text, sample.target) for item in examples)
            assert not any(
                mentions_entity(entity, sample.target)
                for item in triples
                for entity in (item.head, item.tail)
            )


def test_reference_items_never_retrieve_their_own_triples(bundle, retrieval):
    _, retriever = retrieval
    for item in bundle.reference:
        for triple in retriever.retrieve(item, 50, 2):
            assert item.sample_id not in triple.source_ids


def synthetic_pool(split):
    return clean_rows(
        split,
        "test",
        [
            (
                f"{split} Holdings{group} Limited published statement {label} number {group} "
                f"for its public shareholders on the exchange today{suffix}.",
                label,
            )
            for label in SENTIMENT_LABELS
            for group in range(40)
            for suffix in ("", " again")
        ],
    )


def test_hub_reference_has_no_near_duplicate_of_any_evaluation_item(monkeypatch):
    monkeypatch.setattr(loader, "load_phrasebank_rows", lambda: synthetic_pool("phrasebank"))
    monkeypatch.setattr(loader, "load_india_rows", lambda: synthetic_pool("india_market"))
    config = ExperimentConfig(
        phrasebank_n=12, india_n=12, boundary_n=10, reference_n_per_source=60
    )
    data = build_dataset(config, "hub")
    assert len(data.samples) == 34 and data.reference
    leaks = [
        (sample.sample_id, item.sample_id)
        for sample in data.samples
        for item in data.reference
        if jaccard(sample.text, item.text) >= NEAR_DUPLICATE_JACCARD
    ]
    assert leaks == []
