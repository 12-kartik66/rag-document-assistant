"""The two local models. Each is loaded on first use, because importing
sentence_transformers alone can take 20 seconds."""

import threading
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def score(self, question: str, texts: list[str]) -> list[float]: ...


class _LazyModel:
    def __init__(self, name: str):
        self.name = name
        self._model = None
        self._lock = threading.Lock()

    def _create(self):
        raise NotImplementedError

    def load(self):
        with self._lock:  # concurrent first requests must not load it twice
            if self._model is None:
                self._model = self._create()
        return self._model


class SentenceEmbedder(_LazyModel):
    def _create(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.load().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()


class CrossEncoderReranker(_LazyModel):
    def _create(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.name)

    def score(self, question: str, texts: list[str]) -> list[float]:
        pairs = [(question, text) for text in texts]
        return self.load().predict(pairs, batch_size=16, show_progress_bar=False).tolist()
