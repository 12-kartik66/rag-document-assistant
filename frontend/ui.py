"""The Streamlit interface, shared by the API frontend and the single-process cloud app.

It imports nothing from `app`, so the frontend container needs only this folder. Each
entry script passes in a backend with these methods:

    documents() -> list[str]
    ingest(name, data) -> int                 number of chunks added
    delete(name)
    stream(question, k, sources)              yields {"type": "token", "text"} events, then
                                              {"type": "done", "text", "sources"}

They raise BackendError with a message for the user when something goes wrong.
"""

import re

import streamlit as st

TITLE = "RAG Document Assistant"


class BackendError(Exception):
    pass


def render(backend, *, notice: str = "", max_upload_mb: int = 50, max_questions: int | None = None):
    st.title(TITLE)
    documents = _sidebar(backend, notice, max_upload_mb)
    messages = st.session_state.setdefault("messages", [])

    if not messages:
        st.write("Ask a question about your documents. Each question is answered on its own.")
    for message in messages:
        with st.chat_message(message["role"]):
            _show(message)

    asked = sum(message["role"] == "user" for message in messages)
    limit_reached = max_questions is not None and asked >= max_questions
    if limit_reached:
        st.info(f"This demo allows {max_questions} questions per session.")
    question = st.chat_input(
        "Ask about your documents", max_chars=2000, disabled=limit_reached or not documents
    )
    if question and question.strip():
        _ask(backend, question.strip(), messages)


def _sidebar(backend, notice: str, max_upload_mb: int) -> list[str]:
    with st.sidebar:
        st.header("Documents")
        # A new key after each upload empties the uploader.
        round_ = st.session_state.setdefault("upload_round", 0)
        files = st.file_uploader(
            "Add PDF, TXT or Markdown files",
            type=["pdf", "txt", "md", "markdown"],
            accept_multiple_files=True,
            max_upload_size=max_upload_mb,
            key=f"upload-{round_}",
        )
        if notice:
            st.caption(notice)
        if files and st.button("Add to index", type="primary", width="stretch"):
            st.session_state.upload_results = [_ingest(backend, file) for file in files]
            st.session_state.upload_round += 1
            st.rerun()
        for ok, text in st.session_state.pop("upload_results", []):
            (st.success if ok else st.error)(text)

        try:
            documents = backend.documents()
        except BackendError as e:
            st.error(str(e))
            return []
        if not documents:
            st.info("No documents yet. Add one above.")
            return []

        st.multiselect("Search only in", documents, key="sources", placeholder="All documents")
        st.slider(
            "Passages per answer", 2, 20, 8, key="k", help="More passages give a fuller answer."
        )
        with st.expander("Remove a document"):
            name = st.selectbox("Document", documents, label_visibility="collapsed")
            if st.button("Remove", width="stretch"):
                try:
                    backend.delete(name)
                except BackendError as e:
                    st.error(str(e))
                else:
                    st.rerun()
    return documents


def _ingest(backend, file) -> tuple[bool, str]:
    with st.spinner(f"Reading {file.name}..."):
        try:
            count = backend.ingest(file.name, file.getvalue())
        except BackendError as e:
            return False, f"{file.name}: {e}"
    return True, f"{file.name}: added {count} chunks"


def _ask(backend, question: str, messages: list[dict]):
    user = {"role": "user", "text": question}
    messages.append(user)
    with st.chat_message("user"):
        _show(user)

    with st.chat_message("assistant"):
        box = st.empty()
        box.caption("Searching documents...")
        text = ""
        reply = {"role": "assistant", "text": "The answer was cut off. Please ask again.", "error": True}
        try:
            events = backend.stream(question, st.session_state.k, st.session_state.sources or None)
            for event in events:
                if event["type"] == "token":
                    text += event["text"]
                    box.markdown(_escape(text))
                elif event["type"] == "done":
                    reply = {"role": "assistant", "text": event["text"], "sources": event["sources"]}
        except BackendError as e:
            reply = {"role": "assistant", "text": str(e), "error": True}
        box.empty()
        with box.container():
            _show(reply)
    messages.append(reply)


def _show(message: dict):
    if message.get("error"):
        st.error(message["text"])
        return
    st.markdown(_escape(message["text"]))
    sources = message.get("sources")
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for source in sources:
                page = f", page {source['page']}" if source["page"] is not None else ""
                heading = f" · {source['heading']}" if source["heading"] else ""
                st.text(f"[{source['number']}] {source['source']}{page}{heading}")
                st.code(source["text"], language=None, wrap_lines=True)


def _escape(text: str) -> str:
    """Stop Streamlit from treating dollar amounts as LaTeX, and never load remote images."""
    return re.sub(r"!\[", r"!\\[", text.replace("$", r"\$"))
