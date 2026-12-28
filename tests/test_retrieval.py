import json
import uuid
from pathlib import Path

import pytest
from conftest import FakeEmbedder, FakeReranker

from app.config import Settings
from app.models import Chunk
from app.pipeline import RagPipeline, load_models
from app.retrieval import (
    DocumentStore,
    KeywordIndex,
    Retriever,
    chroma_client,
    named_documents,
    reciprocal_rank_fusion,
)
from eval.evaluate import retrieval_results

ROOT = Path(__file__).resolve().parent.parent


def chunks(source, *texts):
    return [Chunk(text, source, page=i + 1, position=i) for i, text in enumerate(texts)]


def test_keyword_search_ranks_rare_words_first():
    index = KeywordIndex(["the cat sat", "the dog sat", "the powercfg tool"])
    assert index.search("the PowerCfg", 3)[0] == 2
    assert index.search("the", 3, allowed={1}) == [1]
    assert index.search("missing", 3) == []
    assert KeywordIndex([]).search("anything", 3) == []


def test_rank_fusion_rewards_agreement():
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0] == "b"


def test_store_round_trip(store):
    original = [Chunk("text", "a.md", None, "Top > Sub", 0), Chunk("more", "a.md", 4, "", 1)]
    store.replace("a.md", original)
    assert set(store.search("text more", 5)) == set(original)
    assert store.documents() == {"a.md": 2}


def test_replacing_removes_the_old_version(store):
    store.replace("a.txt", chunks("a.txt", "old one", "old two"))
    store.replace("a.txt", chunks("a.txt", "new"))
    assert [c.text for c in store.search("old new", 5)] == ["new"]


def test_failed_replacement_keeps_the_old_version(store, monkeypatch):
    store.replace("a.txt", chunks("a.txt", "old"))
    store._batch = 1
    add, calls = store._collection.add, []

    def fail_on_second(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        add(**kwargs)

    monkeypatch.setattr(store._collection, "add", fail_on_second)
    with pytest.raises(RuntimeError):
        store.replace("a.txt", chunks("a.txt", "new one", "new two"))
    assert [c.text for c in store.search("old new", 5)] == ["old"]


def test_large_documents_are_written_in_batches(store):
    store._batch = 3
    store.replace("a.txt", chunks("a.txt", *(f"text {i}" for i in range(10))))
    assert store.documents() == {"a.txt": 10}
    assert store.delete("a.txt")
    assert store.documents() == {}


def test_delete_and_search_when_empty(store):
    assert not store.delete("a.txt")
    assert store.search("anything", 5) == []


def test_search_stays_inside_the_chosen_documents(store):
    store.replace("a.txt", chunks("a.txt", "blue sky"))
    store.replace("b.txt", chunks("b.txt", "blue sea"))
    assert [c.source for c in store.search("blue", 5, ["b.txt"])] == ["b.txt"]
    assert store.search("blue", 5, ["missing.txt"]) == []


def test_stores_do_not_share_documents(make_store):
    a, b = make_store(), make_store()
    a.replace("private.txt", chunks("private.txt", "secret"))
    assert b.documents() == {}
    assert b.search("secret", 5) == []


def test_index_persists_and_rejects_another_embedding_model(tmp_path):
    embedder = FakeEmbedder()
    client = chroma_client(str(tmp_path))
    DocumentStore(client, embedder).replace("a.txt", chunks("a.txt", "kept"))
    assert DocumentStore(client, embedder).documents() == {"a.txt": 1}
    embedder.name = "other"
    with pytest.raises(RuntimeError, match="built with embedding model 'fake'"):
        DocumentStore(client, embedder)


def test_retriever_reranks_and_limits(store):
    store.replace("a.txt", chunks("a.txt", "red", "red green", "red green blue"))
    found = Retriever(store, FakeReranker()).retrieve("red green blue", 2)
    assert [c.text for c in found] == ["red green blue", "red green"]


def test_questions_about_the_document_include_its_opening(store):
    texts = ["A Great Study by Bo Ma", *(f"the paper authors discuss item {i}" for i in range(9))]
    store.replace("a.pdf", chunks("a.pdf", *texts))
    retriever = Retriever(store, FakeReranker())
    found = retriever.retrieve("Who are the authors of the paper?", 3)
    assert found[0].text == texts[0]
    assert len(found) == 3
    assert texts[0] not in [c.text for c in retriever.retrieve("discuss item 4", 3)]


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is in iot 6.pdf?", ["iot 6.pdf"]),
        ("Summarize IOT 61", ["iot 61.pdf"]),
        ("Compare iot 6.pdf and iot 61.pdf", ["iot 6.pdf", "iot 61.pdf"]),
        ("What does the report say?", []),
        ("What does report.pdf say?", ["report.pdf"]),
        ("What does old report.pdf say?", ["old report.pdf"]),
        ("What does myreport.pdf say?", []),
    ],
)
def test_named_documents(question, expected):
    names = ["iot 6.pdf", "iot 61.pdf", "report.pdf", "old report.pdf"]
    assert named_documents(question, names) == expected


@pytest.mark.models
def test_real_models_find_the_right_passage_for_every_sample_question():
    settings = Settings()
    embedder, reranker = load_models(settings)
    store = DocumentStore(chroma_client(None), embedder, f"test-{uuid.uuid4().hex}")
    pipeline = RagPipeline(settings, store, reranker, llm=None)
    sample = ROOT / "deploy" / "sample_document.md"
    pipeline.ingest(sample.name, sample.read_bytes())
    questions = json.loads((ROOT / "eval" / "test_questions.json").read_text(encoding="utf-8"))
    results = retrieval_results(pipeline, questions, k=3)
    assert [r["question"] for r in results if r["rank"] is None] == []
