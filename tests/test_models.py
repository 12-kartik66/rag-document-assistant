"""End-to-end retrieval with the real models. Skip with: pytest -m "not models" """

import json
import uuid
from pathlib import Path

import pytest

from app.config import Settings
from app.pipeline import RagPipeline, load_models
from app.retrieval.store import DocumentStore, chroma_client
from eval.evaluate import retrieval_results

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.models
def test_the_right_passage_is_retrieved_for_every_sample_question():
    settings = Settings()
    embedder, reranker = load_models(settings)
    store = DocumentStore(chroma_client(None), embedder, f"test-{uuid.uuid4().hex}")
    pipeline = RagPipeline(settings, store, reranker, llm=None)
    sample = ROOT / "deploy" / "sample_document.md"
    pipeline.ingest(sample.name, sample.read_bytes())
    questions = json.loads((ROOT / "eval" / "test_questions.json").read_text(encoding="utf-8"))
    results = retrieval_results(pipeline, questions, k=3)
    assert [r["question"] for r in results if r["rank"] is None] == []
