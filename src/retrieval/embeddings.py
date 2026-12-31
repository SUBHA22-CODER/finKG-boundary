import threading
from typing import Protocol

import numpy as np

EMBEDDING_BATCH_SIZE = 16


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


class FastEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name, providers=["CPUExecutionProvider"])

        self.known: dict[str, np.ndarray] = {}
        self.lock = threading.Lock()

    def embed(self, texts: list[str]) -> np.ndarray:
        with self.lock:
            missing = [text for text in dict.fromkeys(texts) if text not in self.known]
            vectors = self.model.embed(missing, batch_size=EMBEDDING_BATCH_SIZE) if missing else ()
            self.known.update(zip(missing, vectors))
            return normalize_rows(np.asarray([self.known[text] for text in texts], dtype=np.float32))


class HashingEmbedder:
    def __init__(self, dimensions: int = 512):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.vectorizer = HashingVectorizer(
            n_features=dimensions, ngram_range=(1, 2), alternate_sign=False, stop_words="english"
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray().astype(np.float32)
