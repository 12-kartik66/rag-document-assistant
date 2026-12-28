"""Find the passages that answer a question: hybrid search over ChromaDB, then re-ranking."""

import math
import re
import threading
import uuid
from collections import Counter, defaultdict
from pathlib import PurePath
from typing import Protocol

import chromadb

from app.models import Chunk

# Local models. Each is loaded on first use, because importing sentence_transformers
# alone can take 20 seconds.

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


# BM25 keyword search. It finds exact terms (names, codes, commands) that embedding
# search tends to miss.

_WORD = re.compile(r"\w+")
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class KeywordIndex:
    def __init__(self, texts: list[str]):
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths = []
        for i, text in enumerate(texts):
            words = tokenize(text)
            self._lengths.append(len(words))
            for word, count in Counter(words).items():
                self._postings[word].append((i, count))
        self._average = (sum(self._lengths) / len(texts) if texts else 0) or 1

    def search(self, query: str, k: int, allowed: set[int] | None = None) -> list[int]:
        """Return the positions of the best matching texts, best first."""
        scores: dict[int, float] = defaultdict(float)
        total = len(self._lengths)
        for word in set(tokenize(query)):
            matches = self._postings.get(word, [])
            idf = math.log(1 + (total - len(matches) + 0.5) / (len(matches) + 0.5))
            for i, count in matches:
                if allowed is not None and i not in allowed:
                    continue
                norm = _K1 * (1 - _B + _B * self._lengths[i] / self._average)
                scores[i] += idf * count * (_K1 + 1) / (count + norm)
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]


# Chunk storage, with vector and keyword search over it

COLLECTION = "rag_documents"


def chroma_client(persist_dir: str | None):
    """Open the database in `persist_dir`, or an in-memory one for None."""
    settings = chromadb.Settings(anonymized_telemetry=False)
    if persist_dir is None:
        return chromadb.EphemeralClient(settings)
    return chromadb.PersistentClient(persist_dir, settings)


class _Snapshot:
    """All chunks in memory, for keyword search and document listings."""

    def __init__(self, ids: list[str], chunks: list[Chunk]):
        self.ids = ids
        self.chunks = dict(zip(ids, chunks))
        self.keywords = KeywordIndex([chunk.content for chunk in chunks])


class DocumentStore:
    def __init__(self, client, embedder: Embedder, collection: str = COLLECTION):
        self._client = client
        self._embedder = embedder
        self._collection = client.get_or_create_collection(
            collection,
            embedding_function=None,
            metadata={"embedding_model": embedder.name},
            configuration={"hnsw": {"space": "cosine"}},
        )
        # An existing collection keeps the metadata it was created with.
        built_with = (self._collection.metadata or {}).get("embedding_model")
        if built_with != embedder.name:
            raise RuntimeError(
                f"The index was built with embedding model {built_with!r}, but EMBEDDING_MODEL is "
                f"{embedder.name!r}. Use the original model, or set CHROMA_PERSIST_DIR to a new "
                "folder and ingest the documents again."
            )
        self._batch = client.get_max_batch_size()
        self._write_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._cached: _Snapshot | None = None

    # Writing

    def replace(self, source: str, chunks: list[Chunk]) -> None:
        """Store a document, replacing any version with the same name.

        The old version is removed only after the new one is saved, so a failure
        part-way never loses a document.
        """
        vectors = self._embedder.embed([chunk.content for chunk in chunks])
        version = uuid.uuid4().hex
        ids = [f"{version}-{i}" for i in range(len(chunks))]
        with self._write_lock:
            old_ids = self._ids(source)
            try:
                for i in range(0, len(ids), self._batch):
                    part = slice(i, i + self._batch)
                    self._collection.add(
                        ids=ids[part],
                        embeddings=vectors[part],
                        documents=[chunk.text for chunk in chunks[part]],
                        metadatas=[_to_metadata(chunk) for chunk in chunks[part]],
                    )
            except Exception:
                self._delete_ids(ids)
                raise
            self._delete_ids(old_ids)

    def delete(self, source: str) -> bool:
        with self._write_lock:
            ids = self._ids(source)
            self._delete_ids(ids)
        return bool(ids)

    def drop(self) -> None:
        self._client.delete_collection(self._collection.name)

    def _ids(self, source: str) -> list[str]:
        return self._collection.get(where={"source": source}, include=[])["ids"]

    def _delete_ids(self, ids: list[str]) -> None:
        for i in range(0, len(ids), self._batch):
            self._collection.delete(ids=ids[i : i + self._batch])
        with self._snapshot_lock:
            self._cached = None

    # Reading

    def _snapshot(self) -> _Snapshot:
        with self._snapshot_lock:
            if self._cached is None:
                rows = self._collection.get(include=["documents", "metadatas"])
                chunks = [_to_chunk(t, m) for t, m in zip(rows["documents"], rows["metadatas"])]
                self._cached = _Snapshot(rows["ids"], chunks)
            return self._cached

    def documents(self) -> dict[str, int]:
        """Document names and their chunk counts, sorted by name."""
        counts = Counter(chunk.source for chunk in self._snapshot().chunks.values())
        return dict(sorted(counts.items(), key=lambda item: item[0].lower()))

    def opening_chunk(self, source: str) -> Chunk | None:
        chunks = [c for c in self._snapshot().chunks.values() if c.source == source]
        return min(chunks, key=lambda c: c.position, default=None)

    def search(self, question: str, k: int, sources: list[str] | None = None) -> list[Chunk]:
        """Merge the vector and keyword results into the best `k` chunks."""
        snapshot = self._snapshot()
        allowed = None
        if sources:
            allowed = {i for i, c in enumerate(snapshot.chunks.values()) if c.source in sources}
        available = len(snapshot.ids) if allowed is None else len(allowed)
        if not available:
            return []

        by_vector = self._collection.query(
            query_embeddings=self._embedder.embed([question]),
            n_results=min(k, available),
            where={"source": {"$in": list(sources)}} if sources else None,
            include=[],
        )["ids"][0]
        by_keyword = [snapshot.ids[i] for i in snapshot.keywords.search(question, k, allowed)]

        ranked = reciprocal_rank_fusion([by_vector, by_keyword])
        # An id can be missing if the document changed between the two reads.
        return [snapshot.chunks[i] for i in ranked if i in snapshot.chunks][:k]


def reciprocal_rank_fusion(rankings: list[list[str]], constant: int = 60) -> list[str]:
    """Combine rankings by position, since their scores aren't comparable."""
    scores: Counter = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1 / (constant + rank)
    return [item for item, _ in scores.most_common()]


def _to_metadata(chunk: Chunk) -> dict:
    metadata = {"source": chunk.source, "heading": chunk.heading, "position": chunk.position}
    if chunk.page is not None:  # Chroma does not accept None values
        metadata["page"] = chunk.page
    return metadata


def _to_chunk(text: str, metadata: dict) -> Chunk:
    return Chunk(
        text=text,
        source=metadata["source"],
        page=metadata.get("page"),
        heading=metadata["heading"],
        position=metadata["position"],
    )


# Choosing the passages the LLM sees: search widely, then re-rank precisely

# Questions about a document as a whole. The answer is usually on the first page, which
# rarely contains words such as "author" and so ranks poorly.
_ABOUT_DOCUMENT = re.compile(
    r"\b(authors?|titled?|who wrote|written by|published?|publication|journal|summar\w+|overview"
    r"|(document|paper|report|file|pdf) about)\b",
    re.IGNORECASE,
)


class Retriever:
    def __init__(self, store: DocumentStore, reranker: Reranker, fetch_multiplier: int = 3):
        self._store = store
        self._reranker = reranker
        self._fetch_multiplier = fetch_multiplier

    def retrieve(self, question: str, k: int, sources: list[str] | None = None) -> list[Chunk]:
        sources = sources or named_documents(question, list(self._store.documents()))
        candidates = self._store.search(question, k * self._fetch_multiplier, sources)
        if not candidates:
            return []

        scores = self._reranker.score(question, [chunk.content for chunk in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        best = [candidates[i] for i in order[:k]]

        if _ABOUT_DOCUMENT.search(question):
            opening = self._store.opening_chunk(best[0].source)
            if opening:
                best = [opening] + [chunk for chunk in best if chunk != opening][: k - 1]
        return best


def named_documents(question: str, names: list[str]) -> list[str]:
    """Return the documents that the question mentions by file name.

    The name without its extension counts only if it has a digit or underscore
    ("iot 6", "exp_4"); otherwise "report.pdf" would capture every use of "report".
    """
    found: dict[str, str] = {}
    for name in names:
        stem = PurePath(name).stem
        for candidate in (name, stem if re.search(r"[\d_]", stem) else None):
            if candidate and re.search(rf"(?<!\w){re.escape(candidate)}(?!\w)", question, re.I):
                found[name] = candidate.lower()
                break
    # "final notes.pdf" also contains "notes.pdf"; keep the longer name.
    return [
        name
        for name, match in found.items()
        if not any(match != other and match in other for other in found.values())
    ]
