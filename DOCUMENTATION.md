# Design

How the assistant is built, and why. For setup and usage, see the [README](README.md).

## Code map

| Path | Responsibility |
|---|---|
| `app/pipeline.py` | `RagPipeline`: ingest, retrieve, ask, stream. Everything else goes through it |
| `app/models.py` | The data types passed between stages: `Page`, `Chunk`, `Source`, `Answer` |
| `app/config.py` | `Settings`, read from the environment |
| `app/ingestion/loader.py` | File bytes to clean text, one `Page` per PDF page |
| `app/ingestion/chunker.py` | Pages to overlapping chunks |
| `app/retrieval/models.py` | The embedding and re-ranking models, loaded on first use |
| `app/retrieval/keyword.py` | BM25 index |
| `app/retrieval/store.py` | ChromaDB storage and hybrid search |
| `app/retrieval/retriever.py` | Candidate search, re-ranking and document detection |
| `app/generation/prompt.py` | Prompt, context limit and citations |
| `app/generation/llm.py` | Groq streaming and error messages |
| `app/main.py`, `app/cli.py` | REST API and command line |
| `frontend/ui.py` | The web interface, shared by both apps below |
| `frontend/streamlit_app.py` | Connects the interface to the REST API |
| `deploy/streamlit_cloud.py` | Connects the interface to an in-process pipeline |
| `eval/evaluate.py` | Retrieval and answer quality |

## Ingestion

1. **Load.** PDFs are read with PDFium, page by page. Text files can be UTF-8, UTF-16 or Windows-1252. Files that are damaged, password protected or without text are rejected before the index is touched.
2. **Chunk.** Text is cut into pieces of up to 800 characters with a 120 character overlap, at a paragraph, line, sentence or word break where possible. Markdown is split at headings first, and each chunk carries its heading path, such as `Guide > Setup`. The size suits the embedding model, which ignores text after 256 tokens.
3. **Store.** The chunks are embedded and saved. When a document replaces an earlier version, the old chunks are deleted only after the new ones are saved.

Uploaded files are not kept, only their text chunks. Deleting a document removes it from the index and never touches your files.

## Answering

1. **Choose documents.** The search covers the documents the user selected, or else those named in the question ("in iot 6.pdf"), or else all of them.
2. **Search.** Vector search and BM25 each return `3 × k` chunks. Reciprocal rank fusion merges the lists by position, because the scores are on different scales.
3. **Re-rank.** The cross-encoder scores each candidate against the question, and the best `k` are kept.
4. **Add the opening.** For questions about a document as a whole (title, authors, summary), its first chunk is included. Title pages rarely contain the words in such questions, so search alone misses them.
5. **Generate.** The passages are numbered and sent to the LLM, which cites them as `[1]`. The numbers are matched back to passages in code, so a citation can't point to a file or page that was not retrieved.

## Decisions

- **No framework.** The pipeline is short enough to call ChromaDB, sentence-transformers and Groq directly. LangChain is needed only for the optional RAGAS evaluation.
- **Keyword index in memory.** It is rebuilt from ChromaDB after each change, so the two can't disagree. This suits thousands of chunks. For millions, use a database with built-in full-text search.
- **Embedding model check.** The index records the model it was built with and refuses to open with another, which would silently return poor results.
- **Isolated visitors.** In the cloud app, every session has its own collection, and all cached data lives on that session's store object.
