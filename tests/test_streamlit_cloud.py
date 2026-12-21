import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.retrieval.vectorstore import get_all_documents, get_all_sources

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "deploy"))
import streamlit_cloud as cloud  # noqa: E402


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(cloud, "get_embeddings", lambda: DeterministicFakeEmbedding(size=8))


def test_new_store_contains_only_the_sample():
    assert get_all_sources(cloud.new_store()) == ["sample_document.md"]


def test_visitors_cannot_see_each_others_uploads():
    a, b = cloud.new_store(), cloud.new_store()
    cloud.index_upload(a, "private.txt", b"secret text")
    assert "private.txt" in get_all_sources(a)
    assert "private.txt" not in get_all_sources(b)
    assert b.similarity_search("secret text", k=5, filter={"source": "private.txt"}) == []


def test_reupload_replaces_and_bad_files_keep_the_old_version():
    vs = cloud.new_store()
    cloud.index_upload(vs, "a.txt", b"old")
    cloud.index_upload(vs, "a.txt", b"new")
    with pytest.raises(ValueError):
        cloud.index_upload(vs, "a.txt", b"   ")
    texts = [d.page_content for d in get_all_documents(vs) if d.metadata["source"] == "a.txt"]
    assert texts == ["new"]


def test_release_clears_cached_documents():
    from app.retrieval import vectorstore

    vs = cloud.new_store()
    get_all_documents(vs, use_cache=True)
    cloud.release_store(vs)
    assert id(vs) not in vectorstore._doc_cache
