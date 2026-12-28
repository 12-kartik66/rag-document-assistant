from types import SimpleNamespace

import groq
import httpx
import pytest

from app.config import Settings
from app.generation.llm import GroqLLM, LLMError
from app.generation.prompt import (
    INSUFFICIENT,
    build_messages,
    cited_sources,
    fit_context,
    normalize_answer,
)
from app.models import Answer, Chunk

CHUNKS = [Chunk("one", "a.pdf", 1), Chunk("two", "a.pdf", 2, "Intro"), Chunk("three", "b.txt")]


def test_messages_number_the_passages():
    system, user = build_messages("Why?", CHUNKS)
    assert INSUFFICIENT in system["content"]
    assert "[2] a.pdf, page 2\nIntro\ntwo\n\n[3] b.txt\nthree" in user["content"]
    assert user["content"].endswith("Question: Why?")


def test_context_limit_keeps_at_least_one_chunk():
    assert fit_context(CHUNKS, 1) == CHUNKS[:1]
    assert fit_context(CHUNKS, 12) == CHUNKS[:2]
    assert fit_context([], 10) == []


def test_only_cited_passages_become_sources():
    def cited(text):
        return [source.number for source in cited_sources(text, CHUNKS)]

    assert cited("A [3]. B [1][3].") == [1, 3]
    assert cited("A [1, 2].") == [1, 2]
    assert cited("A [9] [0] [x].") == []


def test_answer_cleanup():
    assert normalize_answer("Yes 【1】【2†L1-L3】.") == "Yes [1][2]."
    assert normalize_answer('"I don’t have enough information in the provided documents"') == INSUFFICIENT
    assert normalize_answer("") == INSUFFICIENT
    partial = "Paris [1]. I don't have enough information about the height."
    assert normalize_answer(partial) == partial


def test_stream_yields_tokens_then_the_answer(pipeline, llm):
    pipeline.ingest("a.txt", b"The sky is blue.")
    llm.tokens = ["Blue ", "【1", "】."]
    *tokens, answer = pipeline.stream("What colour is the sky?")
    assert tokens == ["Blue ", "[1", "]."]
    assert answer.text == "Blue [1]."
    assert [(s.source, s.text) for s in answer.sources] == [("a.txt", "The sky is blue.")]
    assert "The sky is blue." in llm.messages[1]["content"]


def test_llm_is_not_called_without_passages(pipeline, llm):
    assert pipeline.ask("Anything?") == Answer(INSUFFICIENT)
    assert llm.messages is None


def fake_groq(create):
    llm = GroqLLM(Settings(groq_api_key="key"))
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm


def test_groq_stream_skips_empty_events():
    def event(*texts):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t)) for t in texts])

    llm = fake_groq(lambda **kwargs: iter([event(None), event("Hi"), event(), event("!")]))
    assert list(llm.stream([])) == ["Hi", "!"]


@pytest.mark.parametrize(
    "error, status, message",
    [
        (groq.AuthenticationError, 401, "API key"),
        (groq.RateLimitError, 429, "rate limit"),
        (groq.NotFoundError, 404, "LLM_MODEL"),
        (groq.APIStatusError, 413, "too long"),
        (groq.InternalServerError, 500, "could not answer"),
    ],
)
def test_groq_errors_are_explained(error, status, message):
    def create(**kwargs):
        response = httpx.Response(status, request=httpx.Request("POST", "http://test"))
        raise error("internal detail", response=response, body=None)

    with pytest.raises(LLMError, match=message) as caught:
        list(fake_groq(create).stream([]))
    assert "internal detail" not in str(caught.value)


def test_missing_api_key():
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        list(GroqLLM(Settings()).stream([]))
