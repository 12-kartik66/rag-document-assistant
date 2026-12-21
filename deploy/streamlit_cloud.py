"""Single-process app for Streamlit Community Cloud.

Community Cloud runs one Streamlit script and no separate API server, so this calls
the retrieval pipeline directly instead of going through FastAPI. The app is public,
so each visitor gets a private in-memory index that is dropped when they leave.

Run locally from the project root:
    streamlit run deploy/streamlit_cloud.py
"""

import logging
import os
import sys
import tempfile
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# app.config reads the environment at import time, so load secrets first.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except FileNotFoundError:
    pass  # Local run: app.config falls back to .env

import chromadb  # noqa: E402
from langchain_chroma import Chroma  # noqa: E402

from app.config import GROQ_API_KEY  # noqa: E402
from app.generation.qa_chain import (  # noqa: E402
    INSUFFICIENT_ANSWER,
    clear_retrieval_caches,
    stream_answer,
)
from app.ingestion.chunker import chunk_documents  # noqa: E402
from app.ingestion.loader import load_document  # noqa: E402
from app.retrieval.embedder import get_embeddings  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402
from app.retrieval.vectorstore import (  # noqa: E402
    add_chunks,
    clear_source_cache,
    get_all_sources,
)

SAMPLE = Path(__file__).resolve().parent / "sample_document.md"
MAX_UPLOAD_MB = 10
MAX_CHUNKS = 2000
MAX_QUESTIONS = 20
ALL_DOCUMENTS = "All documents"

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Loading models (first start takes a minute)...")
def load_models():
    get_embeddings()
    get_reranker()
    return True


def index_file(vs, path: Path, name: str) -> int:
    """Index a file under its display name, replacing any earlier version of it."""
    pages = load_document(str(path))
    for page in pages:
        page["metadata"]["source"] = name
    chunks = chunk_documents(pages)
    if not chunks:
        raise ValueError("No extractable text found in document")
    if len(chunks) > MAX_CHUNKS:
        raise ValueError("Document is too long for this demo")
    vs.delete(where={"source": name})
    add_chunks(vs, chunks)
    clear_source_cache(vs)
    clear_retrieval_caches()
    return len(chunks)


def index_upload(vs, name: str, data: bytes) -> int:
    name = Path(name).name
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{Path(name).suffix}"
        path.write_bytes(data)
        return index_file(vs, path, name)


def release_store(vs):
    # The pipeline caches are keyed by id(vs). Clear them so a later visitor's store
    # that reuses the same id can never see this visitor's documents.
    clear_source_cache(vs)
    clear_retrieval_caches()
    vs.delete_collection()


def new_store():
    vs = Chroma(
        collection_name=f"session-{uuid.uuid4().hex}",
        embedding_function=get_embeddings(),
        client=chromadb.EphemeralClient(),
    )
    clear_source_cache(vs)
    index_file(vs, SAMPLE, SAMPLE.name)
    return vs


@st.cache_resource(scope="session", on_release=release_store, show_spinner="Preparing your workspace...")
def get_session_store():
    return new_store()


def sidebar(vs):
    st.sidebar.header("Upload Document")
    uploaded = st.sidebar.file_uploader(
        "Choose a file", type=["pdf", "txt", "md"], max_upload_size=MAX_UPLOAD_MB
    )
    st.sidebar.caption(
        "Public demo: your files are visible only to you and are deleted after your session. "
        "Excerpts are sent to the Groq API to answer questions, so avoid confidential files."
    )
    if uploaded and st.sidebar.button("Ingest"):
        with st.spinner("Processing document..."):
            try:
                count = index_upload(vs, uploaded.name, uploaded.getvalue())
                st.sidebar.success(f"Added {count} chunks from {uploaded.name}")
            except ValueError as e:
                st.sidebar.error(str(e))
            except Exception:
                logger.exception("Ingestion failed")
                st.sidebar.error("Could not read this file. It may be damaged or encrypted.")

    st.sidebar.header("Documents")
    choice = st.sidebar.selectbox(
        "Filter by document", options=[ALL_DOCUMENTS] + get_all_sources(vs)
    )
    return None if choice == ALL_DOCUMENTS else choice


def show_sources(sources):
    if not sources:
        return
    with st.expander("Sources"):
        for name, page in sources:
            st.write(f"- {name} (page {page})" if page is not None else f"- {name}")


def answer(vs, question, source, k):
    box = st.empty()
    text, sources = "", []
    try:
        with st.spinner("Searching documents..."):
            for content, final_sources in stream_answer(vs, question, source=source, k=k):
                if final_sources is not None:
                    sources = final_sources
                if content:
                    text += content
                    box.markdown(text)
    except Exception:
        logger.exception("Answer failed")
        box.empty()
        st.error("The language model is unavailable or over its free limit. Try again in a minute.")
        return
    text = text or INSUFFICIENT_ANSWER
    box.markdown(text)
    st.session_state.result = (question, text, sources)
    show_sources(sources)


def main():
    st.set_page_config(page_title="RAG Document Assistant", layout="wide")
    st.title("RAG Document Assistant")
    if not GROQ_API_KEY:
        st.error("GROQ_API_KEY is not set. Add it in the app's Secrets settings.")
        st.stop()

    load_models()
    vs = get_session_store()
    source = sidebar(vs)

    st.write("Ask about the sample document, or upload your own in the sidebar.")
    with st.form("ask"):
        question = st.text_input(
            "Your question", placeholder="Why does the assistant re-rank search results?", max_chars=500
        )
        k = st.slider("Detail level (number of context chunks to retrieve)", 2, 20, 8)
        submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        st.session_state.pop("result", None)
        asked = st.session_state.get("asked", 0)
        if asked >= MAX_QUESTIONS:
            st.warning(f"This demo allows {MAX_QUESTIONS} questions per session.")
            return
        st.session_state.asked = asked + 1
        answer(vs, question.strip(), source, k)
    elif "result" in st.session_state:
        asked_question, text, sources = st.session_state.result
        st.caption(asked_question)
        st.markdown(text)
        show_sources(sources)


if __name__ == "__main__":
    main()
