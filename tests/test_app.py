"""The API, the command line and the settings."""

import json

import pytest
from conftest import make_pdf
from fastapi.testclient import TestClient

from app import cli
from app.config import Settings
from app.generation.llm import LLMError
from app.generation.prompt import INSUFFICIENT
from app.main import create_app


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(pipeline)) as client:
        yield client


def upload(client, name, data):
    return client.post("/documents", files={"file": (name, data)})


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line]


def test_upload_list_and_delete(client):
    assert client.get("/health").json() == {"status": "ok"}
    response = upload(client, "my notes #1.pdf", make_pdf("Hello world"))
    assert (response.status_code, response.json()) == (201, {"name": "my notes #1.pdf", "chunks": 1})
    listed = {"documents": [{"name": "my notes #1.pdf", "chunks": 1}]}
    assert client.get("/documents").json() == listed
    assert client.delete("/documents/my%20notes%20%231.pdf").status_code == 204
    assert client.delete("/documents/my%20notes%20%231.pdf").status_code == 404
    assert client.get("/documents").json() == {"documents": []}


def test_paths_are_removed_from_file_names(client):
    assert upload(client, "..\\..\\etc/evil.txt", b"text").json()["name"] == "evil.txt"


def test_bad_upload_keeps_the_indexed_version(client):
    upload(client, "a.pdf", make_pdf("Good"))
    assert upload(client, "a.pdf", b"broken").status_code == 400
    assert client.get("/documents").json()["documents"] == [{"name": "a.pdf", "chunks": 1}]


def test_upload_size_limit(client):
    limit = 1024 * 1024
    response = upload(client, "a.txt", b"a" * (limit + 1))
    assert (response.status_code, response.json()["detail"]) == (400, "The file is larger than 1 MB.")
    assert upload(client, "a.txt", b"a " * (limit // 2)).status_code == 201


def test_ask(client):
    upload(client, "a.txt", b"The sky is blue.")
    answer = client.post("/ask", json={"question": "What colour is the sky?"}).json()
    assert answer["text"] == "The answer is here [1]."
    assert answer["sources"] == [
        {"number": 1, "source": "a.txt", "page": None, "heading": "", "text": "The sky is blue."}
    ]


@pytest.mark.parametrize("body", [{}, {"question": "  "}, {"question": "x", "k": 0}, {"question": "x", "k": 21}])
def test_invalid_questions(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_stream(client):
    upload(client, "a.txt", b"The sky is blue.")
    result = events(client.post("/ask/stream", json={"question": "sky?", "sources": ["a.txt"]}))
    assert [e["type"] for e in result] == ["token", "token", "token", "done"]
    assert result[-1]["sources"][0]["source"] == "a.txt"
    result = events(client.post("/ask/stream", json={"question": "sky?", "sources": ["other.txt"]}))
    assert result == [{"type": "done", "text": INSUFFICIENT, "sources": []}]


def test_llm_errors_are_reported_and_others_hidden(client, llm):
    upload(client, "a.txt", b"The sky is blue.")
    llm.error = LLMError("Rate limited")
    assert client.post("/ask", json={"question": "sky?"}).status_code == 502
    last = events(client.post("/ask/stream", json={"question": "sky?"}))[-1]
    assert last == {"type": "error", "message": "Rate limited"}
    llm.error = RuntimeError("secret detail")
    last = events(client.post("/ask/stream", json={"question": "sky?"}))[-1]
    assert last["type"] == "error" and "secret" not in last["message"]


def test_cli(pipeline, tmp_path, capsys):
    (tmp_path / "a.txt").write_text("The sky is blue.")
    (tmp_path / "ignored.png").write_bytes(b"x")
    assert cli.main(["ingest", str(tmp_path)], pipeline) == 0
    assert cli.main(["list"], pipeline) == 0
    assert cli.main(["ask", "What colour is the sky?"], pipeline) == 0
    out = capsys.readouterr().out
    assert "a.txt: 1 chunks" in out and "ignored" not in out
    assert "The answer is here [1]." in out and "[1] a.txt" in out
    assert cli.main(["delete", "a.txt"], pipeline) == 0
    assert cli.main(["delete", "a.txt"], pipeline) == 1


def test_cli_continues_after_a_bad_file(pipeline, tmp_path, capsys):
    good = tmp_path / "good.txt"
    good.write_text("text")
    assert cli.main(["ingest", str(tmp_path / "missing.txt"), str(good)], pipeline) == 1
    assert list(pipeline.store.documents()) == ["good.txt"]


def test_settings(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_K", "5")
    monkeypatch.setenv("LLM_MODEL", "")
    settings = Settings.from_env(max_upload_mb=3)
    assert (settings.retrieval_k, settings.max_upload_mb) == (5, 3)
    assert settings.llm_model == Settings.llm_model
    monkeypatch.setenv("RETRIEVAL_K", "many")
    with pytest.raises(ValueError, match="RETRIEVAL_K must be a int"):
        Settings.from_env()
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(chunk_size=100, chunk_overlap=50)
