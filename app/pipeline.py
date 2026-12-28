"""The whole assistant behind one class, used by the API, the CLI, the cloud app and eval."""

import re
from collections.abc import Iterator

from app.config import Settings
from app.generation.llm import GroqLLM
from app.generation.prompt import (
    INSUFFICIENT,
    build_messages,
    cited_sources,
    fit_context,
    normalize_answer,
    normalize_token,
)
from app.ingestion.chunker import chunk_pages
from app.ingestion.loader import DocumentError, load_document
from app.models import Answer, Chunk
from app.retrieval.models import CrossEncoderReranker, Embedder, Reranker, SentenceEmbedder
from app.retrieval.retriever import Retriever
from app.retrieval.store import DocumentStore, chroma_client

MAX_K = 20


class RagPipeline:
    def __init__(self, settings: Settings, store: DocumentStore, reranker: Reranker, llm):
        self.settings = settings
        self.store = store
        self._retriever = Retriever(store, reranker, settings.retrieval_fetch_multiplier)
        self._llm = llm

    def ingest(self, filename: str, data: bytes) -> tuple[str, int]:
        """Index a file and return its stored name and number of chunks."""
        settings = self.settings
        name = re.split(r"[\\/]", filename)[-1].strip()
        if not name:
            raise DocumentError("The file has no name.")
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise DocumentError(f"The file is larger than {settings.max_upload_mb} MB.")
        pages = load_document(name, data)
        chunks = chunk_pages(pages, name, settings.chunk_size, settings.chunk_overlap)
        if len(chunks) > settings.max_chunks_per_document:
            raise DocumentError("The document is too long.")
        self.store.replace(name, chunks)
        return name, len(chunks)

    def retrieve(
        self, question: str, k: int | None = None, sources: list[str] | None = None
    ) -> list[Chunk]:
        k = max(1, min(k or self.settings.retrieval_k, MAX_K))
        chunks = self._retriever.retrieve(question, k, sources)
        return fit_context(chunks, self.settings.max_context_chars)

    def stream(
        self, question: str, k: int | None = None, sources: list[str] | None = None
    ) -> Iterator[str | Answer]:
        """Yield the answer text as it is written, then one final Answer.

        Show the final Answer in place of the streamed text: its citations are cleaned up.
        """
        chunks = self.retrieve(question, k, sources)
        if not chunks:
            yield Answer(INSUFFICIENT)
            return
        parts = []
        for token in self._llm.stream(build_messages(question, chunks)):
            token = normalize_token(token)
            parts.append(token)
            yield token
        text = normalize_answer("".join(parts))
        yield Answer(text, cited_sources(text, chunks))

    def ask(self, question: str, k: int | None = None, sources: list[str] | None = None) -> Answer:
        *_, answer = self.stream(question, k, sources)
        return answer


def load_models(settings: Settings) -> tuple[SentenceEmbedder, CrossEncoderReranker]:
    """Create the model wrappers. Call .load() on them to load the weights now."""
    return SentenceEmbedder(settings.embedding_model), CrossEncoderReranker(settings.reranker_model)


def build_pipeline(settings: Settings, embedder: Embedder, reranker: Reranker) -> RagPipeline:
    """The standard pipeline, saved in settings.chroma_persist_dir."""
    store = DocumentStore(chroma_client(settings.chroma_persist_dir), embedder)
    return RagPipeline(settings, store, reranker, GroqLLM(settings))
