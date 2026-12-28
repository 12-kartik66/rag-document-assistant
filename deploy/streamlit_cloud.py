"""Single-process app for Streamlit Community Cloud, which can't run a separate API server.

The app is public, so each visitor gets a private in-memory index that is deleted when
their session ends. Run it locally with: streamlit run deploy/streamlit_cloud.py
"""

import logging
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from app.config import Settings  # noqa: E402
from app.generation.llm import GroqLLM, LLMError  # noqa: E402
from app.ingestion.loader import DocumentError  # noqa: E402
from app.models import Answer  # noqa: E402
from app.pipeline import RagPipeline, load_models  # noqa: E402
from app.retrieval.store import DocumentStore, chroma_client  # noqa: E402
from frontend.ui import TITLE, BackendError, render  # noqa: E402

SAMPLE = HERE / "sample_document.md"
MAX_UPLOAD_MB = 10
MAX_CHUNKS = 1500
MAX_QUESTIONS = 20
NOTICE = (
    "Public demo: your files are visible only to you and are deleted after your session. "
    "Excerpts are sent to the Groq API to answer questions, so avoid confidential files."
)

logger = logging.getLogger(__name__)


class LocalBackend:
    def __init__(self, pipeline: RagPipeline):
        self._pipeline = pipeline

    def documents(self) -> list[str]:
        return list(self._pipeline.store.documents())

    def ingest(self, name: str, data: bytes) -> int:
        try:
            return self._pipeline.ingest(name, data)[1]
        except DocumentError as e:
            raise BackendError(str(e)) from e
        except Exception as e:
            logger.exception("Ingestion failed")
            raise BackendError("Something went wrong while reading this file.") from e

    def delete(self, name: str):
        self._pipeline.store.delete(name)

    def stream(self, question: str, k: int, sources: list[str] | None):
        try:
            for item in self._pipeline.stream(question, k, sources):
                if isinstance(item, Answer):
                    yield {"type": "done", **asdict(item)}
                else:
                    yield {"type": "token", "text": item}
        except LLMError as e:
            raise BackendError(str(e)) from e
        except Exception as e:
            logger.exception("Answering failed")
            raise BackendError("Something went wrong. Try again in a minute.") from e


def new_pipeline(settings: Settings, embedder, reranker) -> RagPipeline:
    """A pipeline with its own private collection, holding only the sample document."""
    store = DocumentStore(chroma_client(None), embedder, f"session-{uuid.uuid4().hex}")
    pipeline = RagPipeline(settings, store, reranker, GroqLLM(settings))
    pipeline.ingest(SAMPLE.name, SAMPLE.read_bytes())
    return pipeline


@st.cache_resource(show_spinner="Loading models (the first start takes a minute)...")
def get_models(_settings: Settings):
    models = load_models(_settings)
    for model in models:
        model.load()
    return models


@st.cache_resource(
    scope="session",
    on_release=lambda pipeline: pipeline.store.drop(),
    show_spinner="Preparing your workspace...",
)
def get_session_pipeline(_settings: Settings) -> RagPipeline:
    return new_pipeline(_settings, *get_models(_settings))


def get_settings() -> Settings:
    limits = {"max_upload_mb": MAX_UPLOAD_MB, "max_chunks_per_document": MAX_CHUNKS}
    try:
        if "GROQ_API_KEY" in st.secrets:
            limits["groq_api_key"] = st.secrets["GROQ_API_KEY"]
    except FileNotFoundError:
        pass  # Running locally without secrets: the key comes from .env
    return Settings.from_env(**limits)


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    settings = get_settings()
    if not settings.groq_api_key:
        st.error("GROQ_API_KEY is not set. Add it in the app's Secrets settings.")
        st.stop()
    render(
        LocalBackend(get_session_pipeline(settings)),
        notice=NOTICE,
        max_upload_mb=MAX_UPLOAD_MB,
        max_questions=MAX_QUESTIONS,
    )


if __name__ == "__main__":
    main()
