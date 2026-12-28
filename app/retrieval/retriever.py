"""Choose the passages the LLM sees: search widely, then re-rank precisely."""

import re
from pathlib import PurePath

from app.models import Chunk
from app.retrieval.models import Reranker
from app.retrieval.store import DocumentStore

# Questions about a document as a whole. The answer is usually on the first page, which
# rarely contains words such as "author" and so ranks poorly.
_ABOUT_DOCUMENT = re.compile(
    r"\b(authors?|titled?|who wrote|written by|published?|publication|journal|summar\w+|overview"
    r"|(document|paper|report|file|pdf) about)\b",
    re.IGNORECASE,
)


class Retriever:
    def __init__(self, store: DocumentStore, reranker: Reranker, fetch_multiplier: int = 3):
        self._store = store
        self._reranker = reranker
        self._fetch_multiplier = fetch_multiplier

    def retrieve(self, question: str, k: int, sources: list[str] | None = None) -> list[Chunk]:
        sources = sources or named_documents(question, list(self._store.documents()))
        candidates = self._store.search(question, k * self._fetch_multiplier, sources)
        if not candidates:
            return []

        scores = self._reranker.score(question, [chunk.content for chunk in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        best = [candidates[i] for i in order[:k]]

        if _ABOUT_DOCUMENT.search(question):
            opening = self._store.opening_chunk(best[0].source)
            if opening:
                best = [opening] + [chunk for chunk in best if chunk != opening][: k - 1]
        return best


def named_documents(question: str, names: list[str]) -> list[str]:
    """Return the documents that the question mentions by file name.

    The name without its extension counts only if it has a digit or underscore
    ("iot 6", "exp_4"); otherwise "report.pdf" would capture every use of "report".
    """
    found: dict[str, str] = {}
    for name in names:
        stem = PurePath(name).stem
        for candidate in (name, stem if re.search(r"[\d_]", stem) else None):
            if candidate and re.search(rf"(?<!\w){re.escape(candidate)}(?!\w)", question, re.I):
                found[name] = candidate.lower()
                break
    # "final notes.pdf" also contains "notes.pdf"; keep the longer name.
    return [
        name
        for name, match in found.items()
        if not any(match != other and match in other for other in found.values())
    ]
