"""Run the real Streamlit scripts headlessly."""

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import FakeEmbedder, FakeReranker
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.main import create_app

ROOT = Path(__file__).resolve().parent.parent


def fake_ui(limit=None):
    import streamlit as st
    from ui import BackendError, render

    class Backend:
        def documents(self):
            return ["a.txt", "b.txt"]

        def stream(self, question, k, sources):
            if question == "fail":
                raise BackendError("Rate limited")
            yield {"type": "token", "text": "It costs $5 "}
            if question == "cut":
                return
            source = {"number": 1, "source": "a.txt", "page": 2, "heading": "", "text": "Price: $5"}
            yield {"type": "done", "text": f"It costs $5 [1]. k={k} {sources}", "sources": [source]}

        def delete(self, name):
            st.session_state.deleted = name

    render(Backend(), max_questions=limit)


def test_question_shows_answer_and_sources():
    app = AppTest.from_function(fake_ui).run()
    app.multiselect(key="sources").set_value(["b.txt"])
    app.slider(key="k").set_value(4)
    app.chat_input[0].set_value("Price?").run()
    assert not app.exception
    answer = app.chat_message[1]
    assert answer.markdown[0].value == r"It costs \$5 [1]. k=4 ['b.txt']"
    assert answer.expander[0].label == "Sources (1)"
    assert answer.text[0].value == "[1] a.txt, page 2"
    app.run()  # The conversation survives a rerun.
    assert len(app.chat_message) == 2


@pytest.mark.parametrize("question, error", [("fail", "Rate limited"), ("cut", "cut off")])
def test_failed_answers_show_an_error(question, error):
    app = AppTest.from_function(fake_ui).run()
    app.chat_input[0].set_value(question).run()
    assert error in app.chat_message[1].error[0].value


def test_question_limit():
    app = AppTest.from_function(fake_ui, kwargs={"limit": 1}).run()
    app.chat_input[0].set_value("Price?").run()
    app.run()
    assert app.chat_input[0].disabled


def test_remove_document():
    app = AppTest.from_function(fake_ui).run()
    app.button[0].click().run()
    assert app.session_state.deleted == "a.txt"


def test_api_frontend(pipeline, monkeypatch):
    """The frontend against the real API, connected in memory instead of over a socket."""
    import requests
    import streamlit_app

    with TestClient(create_app(pipeline)) as client:

        def request(method, url, stream=False, timeout=None, **kwargs):
            reply = client.request(method, url.removeprefix(streamlit_app.API_URL), **kwargs)
            response = requests.Response()
            response.status_code, response.raw = reply.status_code, io.BytesIO(reply.content)
            return response

        monkeypatch.setattr(requests, "request", request)
        backend = streamlit_app.ApiBackend()
        assert backend.ingest("a #1.txt", b"The sky is blue.") == 1
        assert backend.documents() == ["a #1.txt"]
        *_, done = backend.stream("sky?", 3, None)
        assert done["type"] == "done" and done["sources"][0]["source"] == "a #1.txt"
        with pytest.raises(streamlit_app.BackendError, match="Unsupported"):
            backend.ingest("a.exe", b"x")
        backend.delete("a #1.txt")
        assert backend.documents() == []


def test_api_frontend_when_the_api_is_down(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    sys.modules.pop("streamlit_app", None)
    app = AppTest.from_file(str(ROOT / "frontend/streamlit_app.py")).run(timeout=30)
    assert not app.exception
    assert "Could not reach the API" in app.sidebar.error[0].value


def test_cloud_app_starts_with_a_private_sample(monkeypatch):
    import app.pipeline

    models = [SimpleNamespace(load=lambda: None) for _ in range(2)]
    fakes = FakeEmbedder(), FakeReranker()
    for model, fake in zip(models, fakes):
        model.__dict__.update({n: getattr(fake, n) for n in ("name", "embed", "score") if hasattr(fake, n)})
    monkeypatch.setattr(app.pipeline, "load_models", lambda settings: models)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    page = AppTest.from_file(str(ROOT / "deploy/streamlit_cloud.py")).run(timeout=30)
    assert not page.exception
    assert page.multiselect(key="sources").options == ["sample_document.md"]
