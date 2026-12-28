# RAG Document Assistant

Ask questions about your own PDF, TXT and Markdown files. Answers come only from the documents, and every claim links to the passage that supports it. If the documents don't contain the answer, the assistant says so.

## Features

- **Hybrid search**: vector search for meaning and BM25 for exact terms, merged by rank
- **Re-ranking**: a cross-encoder picks the best passages from the search results
- **Numbered citations**: each `[1]` in an answer opens the exact passage, with its file and page
- **Streaming**: answers appear as they are written
- **Document filter**: search everything, or only the files you choose or name in the question
- **Three ways to use it**: web interface, REST API and command line
- **Evaluation**: a fast local retrieval test, and optional RAGAS scores

## How it works

```
 upload ──▶ extract text ──▶ split into chunks ──▶ embed (MiniLM) ──▶ ChromaDB
                                                                         │
 question ──▶ vector search + BM25 ◀─────────────────────────────────────┘
                     │
                     ▼
              cross-encoder re-ranking ──▶ Groq LLM ──▶ answer with [n] citations
```

Embedding, search and re-ranking run on your computer. Only the question and the selected passages are sent to Groq. [DOCUMENTATION.md](DOCUMENTATION.md) explains the design.

## Setup

You need Python 3.11 or newer and a free [Groq API key](https://console.groq.com/keys).

```bash
python -m venv venv
venv\Scripts\activate             # Windows
source venv/bin/activate          # Mac/Linux

pip install -r requirements.txt -r frontend/requirements.txt

copy .env.example .env            # Windows
cp .env.example .env              # Mac/Linux
```

Put your key in `.env`, then start the API and the web interface in two terminals:

```bash
uvicorn app.main:app
streamlit run frontend/streamlit_app.py
```

Open http://localhost:8501. The first start downloads the two models (about 200 MB).

### With Docker

```bash
docker compose up --build
```

### Command line

```bash
python -m app.cli ingest data/raw        # files or folders
python -m app.cli list
python -m app.cli ask "What is green IT?"
python -m app.cli delete notes.pdf
```

Stop the API first. ChromaDB does not support two processes using the same folder.

## API

Interactive docs are at http://localhost:8000/docs. The API has no login, so don't expose it to the internet as it is.

| Endpoint | Description |
|---|---|
| `GET /documents` | List the indexed documents |
| `POST /documents` | Upload a file (form field `file`). The same name replaces the earlier version |
| `DELETE /documents/{name}` | Remove a document from the index |
| `POST /ask` | JSON body: `question`, optional `k` (1-20) and `sources` (list of names) |
| `POST /ask/stream` | The same, as server-sent events: `token`, then `done` or `error` |
| `GET /health` | Health check |

## Settings

Set these in `.env`. [.env.example](.env.example) lists the most useful ones, and [app/config.py](app/config.py) has all of them.

After changing `CHUNK_SIZE` or `CHUNK_OVERLAP`, ingest your documents again. A different `EMBEDDING_MODEL` needs a new `CHROMA_PERSIST_DIR` as well.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # everything
pytest -m "not models"      # skip the slow test that loads the real models
```

## Evaluation

```bash
python -m eval.evaluate                 # is the right passage retrieved? (local)

pip install -r eval/requirements.txt
python -m eval.evaluate --ragas         # also grades the answers, using the Groq API
```

This tests the sample document. Use `--documents` and `--questions` to test your own.

## Deploying to Streamlit Community Cloud

`deploy/streamlit_cloud.py` runs everything in one process. Each visitor gets a private in-memory index that is deleted after their session.

1. On [share.streamlit.io](https://share.streamlit.io), create an app from this repo with `deploy/streamlit_cloud.py` as the main file.
2. In **Advanced settings**, choose Python 3.12 and add the secret `GROQ_API_KEY = "your-key"`.

## Limitations

- Scanned PDFs need OCR first.
- Each question is answered on its own, so follow-ups must repeat their subject.

## License

[MIT](LICENSE)
