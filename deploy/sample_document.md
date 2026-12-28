# How the RAG Document Assistant Works

This sample document describes the assistant itself, so you can try it without uploading a file.

## What it does

The assistant answers questions about PDF, TXT and Markdown files. It answers only from the passages it retrieves. Each claim carries a number that points to the passage it came from, with the file name, and the page for PDFs. If the answer is not in the documents, it says so.

## Ingestion

Each file is split into chunks of up to 800 characters with a 120 character overlap. The overlap keeps a sentence that crosses a boundary readable. Markdown files are split at headings first, and each chunk keeps the path of headings above it.

Every chunk is converted into a vector of 384 numbers by the all-MiniLM-L6-v2 embedding model and stored in ChromaDB, a vector database. Uploading a file with the same name replaces the earlier version.

## Hybrid search

A question is searched in two ways at once. Vector search finds passages with a similar meaning, even when the words differ. BM25 keyword search finds exact terms such as names, codes and commands. Reciprocal rank fusion merges the two result lists by position, because their scores cannot be compared directly.

## Re-ranking

The search collects three times as many candidates as needed, which is 24 by default. Then a cross-encoder model, ms-marco-MiniLM-L-6-v2, reads the question together with each candidate, and the best 8 are kept.

The cross-encoder is more accurate than search but too slow to run on every chunk, so it only scores the candidates.

## Answer generation

The best chunks are sent to a large language model hosted on Groq. The temperature is set to 0 so that answers stay consistent. At most 18,000 characters of context are sent with each question.

## Limitations

Scanned PDFs do not work, because the assistant has no optical character recognition (OCR). Each question is answered on its own, so a follow-up question must repeat its subject. Very short questions can match the wrong section, so adding detail usually gives a better answer.
