# How the RAG Document Assistant Works

This sample document describes the assistant itself, so you can try it without uploading a file.

## What it does

The assistant answers questions about PDF, TXT and Markdown files. It answers only from the text it retrieves and cites the file, and the page for PDFs. If the answer is not in the documents, it says so.

## Ingestion

Each file is split into chunks of up to 500 characters with a 50 character overlap. The overlap keeps a sentence that crosses a boundary readable. Markdown files are split at headings first, and each chunk keeps its section heading.

Every chunk is converted into a vector of 384 numbers by the all-MiniLM-L6-v2 embedding model and stored in ChromaDB, a vector database.

## Retrieval and re-ranking

A question goes through two stages. First, vector search quickly finds candidates: three times as many chunks as needed, which is 24 by default. Then a cross-encoder model, ms-marco-MiniLM-L-6-v2, reads the question together with each candidate and keeps the best 8.

Re-ranking is used because vector search is fast but approximate. The cross-encoder is more accurate but too slow to run on every chunk, so it only scores the candidates.

## Answer generation

The best chunks are sent to a large language model hosted on Groq. The temperature is set to 0 so that answers stay consistent. At most 12,000 characters of context are sent with each question.

## Limitations

Scanned PDFs do not work, because the assistant has no optical character recognition (OCR). Very short questions can match the wrong section, so adding detail usually gives a better answer.
