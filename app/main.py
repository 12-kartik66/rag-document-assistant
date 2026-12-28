"""HTTP API. Start with: uvicorn app.main:app"""

import json
import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

from app.config import Settings
from app.generation.llm import LLMError
from app.ingestion.loader import DocumentError
from app.models import Answer
from app.pipeline import MAX_K, RagPipeline, build_pipeline, load_models

logger = logging.getLogger(__name__)


class Question(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    k: int | None = Field(None, ge=1, le=MAX_K, description="Number of passages to use")
    sources: list[str] | None = Field(None, description="Limit the search to these documents")


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    """Tests pass in a pipeline; otherwise one is built from the environment at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pipeline is not None:
            app.state.pipeline = pipeline
        else:
            settings = Settings.from_env()
            models = load_models(settings)
            app.state.pipeline = build_pipeline(settings, *models)
            # Load the weights in the background: the server starts at once, and a request
            # that arrives early waits only for the time that is left.
            threading.Thread(target=lambda: [m.load() for m in models], daemon=True).start()
        yield

    app = FastAPI(title="RAG Document Assistant", version="2.0.0", lifespan=lifespan)

    # The endpoints are plain functions, so FastAPI runs their blocking work in a thread pool.

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/documents")
    def list_documents(request: Request):
        documents = request.app.state.pipeline.store.documents()
        return {"documents": [{"name": n, "chunks": c} for n, c in documents.items()]}

    @app.post("/documents", status_code=201)
    def upload_document(request: Request, file: UploadFile):
        rag = request.app.state.pipeline
        # One byte over the limit is enough for the pipeline to reject the file.
        data = file.file.read(rag.settings.max_upload_mb * 1024 * 1024 + 1)
        try:
            name, chunks = rag.ingest(file.filename or "", data)
        except DocumentError as e:
            raise HTTPException(400, str(e)) from e
        return {"name": name, "chunks": chunks}

    @app.delete("/documents/{name}", status_code=204)
    def delete_document(request: Request, name: str):
        if not request.app.state.pipeline.store.delete(name):
            raise HTTPException(404, "No document with this name")

    @app.post("/ask")
    def ask(request: Request, body: Question):
        try:
            return asdict(request.app.state.pipeline.ask(body.question, body.k, body.sources))
        except LLMError as e:
            raise HTTPException(502, str(e)) from e

    @app.post("/ask/stream")
    def ask_stream(request: Request, body: Question):
        rag = request.app.state.pipeline

        def events():
            try:
                for item in rag.stream(body.question, body.k, body.sources):
                    if isinstance(item, Answer):
                        yield _event("done", **asdict(item))
                    else:
                        yield _event("token", text=item)
            except LLMError as e:
                yield _event("error", message=str(e))
            except Exception:
                logger.exception("Answering failed")
                yield _event("error", message="Something went wrong. See the server log.")

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    return app


def _event(kind: str, **data) -> str:
    return f"data: {json.dumps({'type': kind, **data})}\n\n"


app = create_app()
