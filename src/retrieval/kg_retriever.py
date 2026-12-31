import networkx as nx
import numpy as np

from src.data.entities import GENERIC_TARGET, mentions_entity, word_tokens
from src.retrieval.embeddings import Embedder
from src.retrieval.kg_builder import node_annotation
from src.schemas import KGTriple, RetrievedTriple, SampleRecord


class KGRetriever:
    def __init__(
        self, graph: nx.MultiDiGraph, embedder: Embedder, semantic_weight: float = 0.5
    ):
        self.graph = graph
        self.embedder = embedder
        self.semantic_weight = semantic_weight
        edges = sorted(graph.edges(keys=True, data=True), key=lambda edge: edge[2])
        self.endpoints = [(head, tail) for head, tail, _, _ in edges]
        self.triples = [KGTriple.model_validate(data["triple"]) for _, _, _, data in edges]
        self.matrix = (
            embedder.embed([item.as_sentence() for item in self.triples]) if self.triples else None
        )
        self.incident: dict[str, list[int]] = {}
        for index, nodes in enumerate(self.endpoints):
            for node in set(nodes):
                self.incident.setdefault(node, []).append(index)

    def entity_overlap(self, query_words: set[str], triple: KGTriple) -> float:
        scores = []
        for entity in (triple.head, triple.tail):
            words = set(word_tokens(entity))
            scores.append(len(words & query_words) / len(words) if words else 0.0)
        return max(scores)

    def allowed(self, sample: SampleRecord, triple: KGTriple) -> bool:
        if sample.sample_id in triple.source_ids:
            return False
        if sample.mask_target_evidence:
            return not any(
                mentions_entity(entity, sample.target) for entity in (triple.head, triple.tail)
            )
        return True

    def retrieve(self, sample: SampleRecord, top_k: int, max_hops: int) -> list[RetrievedTriple]:
        if self.matrix is None:
            return []
        query_text = sample.text
        if sample.target != GENERIC_TARGET:
            query_text = f"{sample.target}. {sample.text}"
        semantic = self.matrix @ self.embedder.embed([query_text])[0]
        query_words = set(word_tokens(query_text))
        overlap = np.array([self.entity_overlap(query_words, item) for item in self.triples])
        scores = self.semantic_weight * semantic + (1.0 - self.semantic_weight) * overlap
        permitted = {
            index for index, item in enumerate(self.triples) if self.allowed(sample, item)
        }

        def ranked(candidates: set[int]) -> list[int]:
            return sorted(candidates, key=lambda index: (-scores[index], index))[:top_k]

        selected: dict[int, int] = {index: 1 for index in ranked(permitted)}
        frontier = list(selected)
        for hop in range(2, max_hops + 1):
            nodes = {node for index in frontier for node in self.endpoints[index]}
            neighbors = {index for node in nodes for index in self.incident[node]}
            frontier = ranked((neighbors & permitted) - set(selected))
            selected.update({index: hop for index in frontier})
        return [
            RetrievedTriple(
                **self.triples[index].model_dump(),
                hop=hop,
                score=round(float(scores[index]), 6),
                head_sentic=node_annotation(self.graph, self.endpoints[index][0]),
                tail_sentic=node_annotation(self.graph, self.endpoints[index][1]),
            )
            for index, hop in selected.items()
        ]
