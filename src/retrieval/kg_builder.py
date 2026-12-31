import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.cluster import KMeans

from src.config import ExperimentConfig
from src.data.entities import normalize_entity
from src.llm_client import CachedLLM
from src.prompts import extract_prompt, merge_prompt
from src.retrieval.embeddings import Embedder
from src.schemas import (
    SENTIMENT_LABELS,
    ExtractedTriple,
    KGTriple,
    MergedArticle,
    SampleRecord,
    SenticAnnotation,
    TripleExtraction,
)
from src.symbolic.sentic_enricher import SenticEnricher


def node_key(entity: str, sentiment: str) -> str:
    return f"{normalize_entity(entity)}|{sentiment}"


def cluster_reference(
    reference: list[SampleRecord], embedder: Embedder, config: ExperimentConfig
) -> list[tuple[str, list[SampleRecord]]]:
    clusters: list[tuple[str, list[SampleRecord]]] = []
    for label in SENTIMENT_LABELS:
        members = sorted(
            (item for item in reference if item.gold_label == label), key=lambda item: item.sample_id
        )
        if not members:
            continue
        count = math.ceil(len(members) / config.cluster_size)
        assignments = np.zeros(len(members), dtype=int)
        if count > 1:
            assignments = KMeans(n_clusters=count, n_init=10, random_state=config.seed).fit_predict(
                embedder.embed([item.text for item in members])
            )
        for cluster in range(count):
            group = [item for item, value in zip(members, assignments) if value == cluster]
            for start in range(0, len(group), config.max_cluster_size):
                clusters.append((label, group[start : start + config.max_cluster_size]))
    return clusters


def merge_triples(batches: list[tuple[list[ExtractedTriple], list[str]]]) -> list[KGTriple]:
    merged: dict[tuple[str, str, str, str], KGTriple] = {}
    for triples, source_ids in batches:
        for item in triples:
            head, tail = normalize_entity(item.head), normalize_entity(item.tail)
            relation = normalize_entity(item.relation)
            if not head or not tail or not relation or head == tail:
                continue
            key = (head, relation, tail, item.sentiment)
            if key in merged:
                combined = set(merged[key].source_ids) | set(source_ids)
                merged[key].source_ids = sorted(combined)
            else:
                merged[key] = KGTriple(
                    triple_id="pending", source_ids=sorted(source_ids), **item.model_dump()
                )
    ordered = [merged[key] for key in sorted(merged)]
    for index, item in enumerate(ordered, start=1):
        item.triple_id = f"T{index:04d}"
    return ordered


def extract_cluster(
    llm: CachedLLM, label: str, group: list[SampleRecord]
) -> tuple[list[ExtractedTriple], list[str]]:
    texts = [item.text for item in group]
    article = llm.complete_structured(merge_prompt(texts, label), MergedArticle)
    content = article.value.article if article.value else "\n".join(texts)
    extraction = llm.complete_structured(extract_prompt(content, label), TripleExtraction)
    triples = extraction.value.triples if extraction.value else []
    return triples, [item.sample_id for item in group]


def build_triples(
    reference: list[SampleRecord], embedder: Embedder, llm: CachedLLM, config: ExperimentConfig
) -> tuple[list[KGTriple], int]:
    clusters = cluster_reference(reference, embedder, config)
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        batches = list(executor.map(lambda item: extract_cluster(llm, *item), clusters))
    failed = sum(not triples for triples, _ in batches)
    return merge_triples(batches), failed


def build_graph(triples: list[KGTriple], enricher: SenticEnricher) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for item in triples:
        endpoints = [node_key(item.head, item.sentiment), node_key(item.tail, item.sentiment)]
        for key, name in zip(endpoints, (item.head, item.tail)):
            if key not in graph:
                graph.add_node(
                    key,
                    entity=name,
                    sentiment_cluster=item.sentiment,
                    sentic=enricher.annotate(name).model_dump(),
                )
        graph.add_edge(*endpoints, key=item.triple_id, triple=item.model_dump())
    return graph


def save_graph(graph: nx.MultiDiGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = nx.node_link_data(graph, edges="edges")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def load_graph(path: Path) -> nx.MultiDiGraph:
    return nx.node_link_graph(json.loads(Path(path).read_text(encoding="utf-8")), edges="edges")


def node_annotation(graph: nx.MultiDiGraph, key: str) -> SenticAnnotation:
    return SenticAnnotation.model_validate(graph.nodes[key]["sentic"])
