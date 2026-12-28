"""Chunk storage in ChromaDB, with vector and keyword search over it."""

import threading
import uuid
from collections import Counter

import chromadb

from app.models import Chunk
from app.retrieval.keyword import KeywordIndex
from app.retrieval.models import Embedder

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
