import threading

import numpy as np
import pytest

from src.config import ExperimentConfig
from src.llm_client import CachedLLM
from src.mock_backend import MockBackend
from src.retrieval.embeddings import FastEmbedder
from src.retrieval.kg_builder import (
    build_graph,
    build_triples,
    cluster_reference,
    load_graph,
    merge_triples,
    save_graph,
)
from src.retrieval.kg_retriever import KGRetriever
from src.retrieval.vector_index import VectorIndex
from src.schemas import ExtractedTriple, SampleRecord


def triple(head, relation, tail, sentiment="positive"):
    return ExtractedTriple(head=head, relation=relation, tail=tail, sentiment=sentiment)


def query(text, target, sample_id="query", masked=False):
    return SampleRecord(
        sample_id=sample_id, split="phrasebank", source="test", text=text, target=target,
        gold_label="positive", mask_target_evidence=masked,
    )


@pytest.fixture
def chain(enricher, embedder):
    triples = merge_triples(
        [
            ([triple("Acme Steel", "won", "rail contract")], ["doc-1"]),
            ([triple("rail contract", "supports", "order backlog")], ["doc-2"]),
            ([triple("order backlog", "lifts", "guidance")], ["doc-3"]),
            ([triple("Borealis", "opened", "office", "neutral")], ["doc-4"]),
        ]
    )
    graph = build_graph(triples, enricher)
    return graph, KGRetriever(graph, embedder)


def names(results):
    return {(item.head, item.tail): item.hop for item in results}


def test_retrieval_expands_one_hop_at_a_time(chain):
    _, retriever = chain
    sample = query("Acme Steel gained.", "Acme Steel")
    assert names(retriever.retrieve(sample, 1, 1)) == {("Acme Steel", "rail contract"): 1}
    assert names(retriever.retrieve(sample, 1, 2)) == {
        ("Acme Steel", "rail contract"): 1,
        ("rail contract", "order backlog"): 2,
    }


def test_retrieval_excludes_triples_from_the_query_document(chain):
    _, retriever = chain
    sample = query("Acme Steel won a rail contract.", "Acme Steel", sample_id="doc-1")
    assert ("Acme Steel", "rail contract") not in names(retriever.retrieve(sample, 5, 2))


def test_retrieval_masks_target_triples_for_boundary_items(chain):
    _, retriever = chain
    results = retriever.retrieve(query("Acme Steel won.", "Acme Steel", masked=True), 5, 2)
    assert results
    assert all("Acme" not in item.head + item.tail for item in results)


def test_retrieved_nodes_carry_sentic_annotations(chain):
    _, retriever = chain
    result = retriever.retrieve(query("Acme Steel guidance", "Acme Steel"), 4, 2)
    assert all(item.head_sentic is not None and item.tail_sentic is not None for item in result)


def test_vector_index_excludes_the_query_itself(bundle, embedder):
    index = VectorIndex(bundle.reference, embedder)
    for item in bundle.reference:
        results = index.search(item, 5)
        assert len(results) == 5
        assert item.sample_id not in {result.sample_id for result in results}
    copied = bundle.reference[0].model_copy(update={"sample_id": "renamed"})
    assert copied.text not in {result.text for result in index.search(copied, 5)}


def test_vector_index_masks_target_mentions(bundle, embedder):
    index = VectorIndex(bundle.reference, embedder)
    source = bundle.reference[0]
    masked = query("unrelated statement about shares", source.target, masked=True)
    results = index.search(masked, len(bundle.reference))
    assert source.sample_id not in {item.sample_id for item in results}


def test_nodes_merge_by_normalized_entity_and_sentiment(enricher):
    triples = merge_triples(
        [
            ([triple("Acme Steel", "won", "order")], ["a"]),
            ([triple("ACME  steel", "won", "Order")], ["b"]),
            ([triple("Acme Steel", "lost", "order", "negative")], ["c"]),
            ([triple("same", "is", "Same")], ["d"]),
        ]
    )
    assert len(triples) == 2
    assert {tuple(item.source_ids) for item in triples} == {("a", "b"), ("c",)}
    assert set(build_graph(triples, enricher).nodes) == {
        "acme steel|positive", "order|positive", "acme steel|negative", "order|negative",
    }


def test_clusters_are_single_label_and_complete(bundle, embedder):
    config = ExperimentConfig(cluster_size=3, max_cluster_size=4)
    clusters = cluster_reference(bundle.reference, embedder, config)
    assert all(len(group) <= 4 for _, group in clusters)
    assert all(item.gold_label == label for label, group in clusters for item in group)
    assert sorted(item.sample_id for _, group in clusters for item in group) == sorted(
        item.sample_id for item in bundle.reference
    )


def test_graph_sources_never_include_evaluation_items(bundle, embedder, store, config):
    triples, failed = build_triples(
        bundle.reference, embedder, CachedLLM(MockBackend(), store, config), config
    )
    assert triples and failed == 0
    evaluated = {item.sample_id for item in bundle.samples}
    assert not evaluated & {source for item in triples for source in item.source_ids}


def test_graph_round_trip(chain, tmp_path):
    graph, _ = chain
    save_graph(graph, tmp_path / "graph.json")
    restored = load_graph(tmp_path / "graph.json")
    assert dict(restored.nodes(data=True)) == dict(graph.nodes(data=True))
    assert list(restored.edges(keys=True, data=True)) == list(graph.edges(keys=True, data=True))


def test_empty_graph_returns_nothing(enricher, embedder):
    retriever = KGRetriever(build_graph([], enricher), embedder)
    assert retriever.retrieve(query("text", "Acme"), 5, 2) == []


def test_embedder_computes_each_text_once_and_keeps_order():
    requested = []

    class Model:
        def embed(self, texts, batch_size):
            requested.append(list(texts))
            return (np.array([len(text), 1.0]) for text in texts)

    embedder = FastEmbedder.__new__(FastEmbedder)
    embedder.model, embedder.known, embedder.lock = Model(), {}, threading.Lock()
    first = embedder.embed(["a", "bbb", "a"])
    second = embedder.embed(["bbb", "cc"])
    assert requested == [["a", "bbb"], ["cc"]]
    assert np.allclose(first[0], first[2]) and np.allclose(first[1], second[0])
    assert np.allclose(np.linalg.norm(second, axis=1), 1.0)
