import numpy as np

from src.data.entities import mentions_entity
from src.data.loader import canonical_text
from src.retrieval.embeddings import Embedder
from src.schemas import RetrievedExample, SampleRecord


class VectorIndex:
    def __init__(self, reference: list[SampleRecord], embedder: Embedder):
        if not reference:
            raise ValueError("VectorIndex needs at least one reference item")
        self.reference = reference
        self.embedder = embedder
        self.matrix = embedder.embed([item.text for item in reference])
        self.canonical = [canonical_text(item.text) for item in reference]

    def search(self, sample: SampleRecord, top_k: int) -> list[RetrievedExample]:
        query = self.embedder.embed([sample.text])[0]
        scores = self.matrix @ query
        query_key = canonical_text(sample.text)
        results: list[RetrievedExample] = []
        for index in np.argsort(-scores, kind="stable"):
            item = self.reference[index]
            if item.sample_id == sample.sample_id or self.canonical[index] == query_key:
                continue
            if sample.mask_target_evidence and mentions_entity(item.text, sample.target):
                continue
            results.append(
                RetrievedExample(
                    sample_id=item.sample_id,
                    text=item.text,
                    label=item.gold_label,
                    score=round(float(scores[index]), 6),
                )
            )
            if len(results) == top_k:
                break
        return results
