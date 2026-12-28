"""Fakes for the slow parts: the models and the LLM. ChromaDB runs for real, in memory."""

import math
import uuid
import zlib

import pytest

from app.config import Settings
from app.pipeline import RagPipeline
from app.retrieval.keyword import tokenize
from app.retrieval.store import DocumentStore, chroma_client


class FakeEmbedder:
    """Texts that share words get similar vectors."""

    name = "fake"

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.01] * 64
            for word in tokenize(text):
                vector[zlib.crc32(word.encode()) % 64] += 1
            length = math.hypot(*vector)
            vectors.append([value / length for value in vector])
        return vectors


class FakeReranker:
    """Scores a text by how many of the question's words it contains."""

    def score(self, question, texts):
        words = set(tokenize(question))
        return [len(words & set(tokenize(text))) for text in texts]


class FakeLLM:
    def __init__(self):
        self.tokens = ["The answer ", "is here ", "[1]."]
        self.error = None
        self.messages = None

    def stream(self, messages):
        self.messages = messages
        yield from self.tokens
        if self.error:
            raise self.error


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def make_store(embedder):
    stores = []

    def make():
        stores.append(DocumentStore(chroma_client(None), embedder, f"test-{uuid.uuid4().hex}"))
        return stores[-1]

    yield make
    for store in stores:
        store.drop()


@pytest.fixture
def store(make_store):
    return make_store()


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def pipeline(store, llm):
    return RagPipeline(Settings(max_upload_mb=1), store, FakeReranker(), llm)


def make_pdf(*page_texts: str) -> bytes:
    """Build a minimal PDF with one line of text per page."""
    count = len(page_texts)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(page_texts):
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    out += (
        f"xref\n0 {size}\n0000000000 65535 f \n{table}"
        f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF"
    )
    return out.encode("latin-1")
