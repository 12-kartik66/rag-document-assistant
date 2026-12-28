"""Streaming chat completions from Groq."""

import logging
from collections.abc import Iterator

import groq

from app.config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The LLM call failed. The message is safe to show to the user."""


class GroqLLM:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._client = None

    def stream(self, messages: list[dict]) -> Iterator[str]:
        settings = self._settings
        if not settings.groq_api_key:
            raise LLMError("GROQ_API_KEY is not set.")
        if self._client is None:
            self._client = groq.Groq(
                api_key=settings.groq_api_key,
                timeout=settings.llm_timeout,
                max_retries=settings.llm_max_retries,
            )
        try:
            stream = self._client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=settings.llm_temperature,
                stream=True,
            )
            for event in stream:
                if event.choices and event.choices[0].delta.content:
                    yield event.choices[0].delta.content
        except groq.GroqError as e:
            logger.exception("Groq request failed")
            raise LLMError(_explain(e)) from e


def _explain(error: groq.GroqError) -> str:
    if isinstance(error, groq.AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY."
    if isinstance(error, groq.RateLimitError):
        return "The Groq rate limit was reached. Try again in a minute."
    if isinstance(error, groq.NotFoundError):
        return "Groq does not offer this model. Check LLM_MODEL."
    if isinstance(error, groq.APIStatusError) and error.status_code == 413:
        return "The question and context are too long for this model. Use fewer passages."
    if isinstance(error, groq.APIConnectionError):  # includes timeouts
        return "Could not reach Groq. Check your connection and try again."
    return "The language model could not answer. Try again in a minute."
