"""BM25 keyword search. It finds exact terms (names, codes, commands) that
embedding search tends to miss."""

import math
import re
from collections import Counter, defaultdict

_WORD = re.compile(r"\w+")
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class KeywordIndex:
    def __init__(self, texts: list[str]):
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths = []
        for i, text in enumerate(texts):
            words = tokenize(text)
            self._lengths.append(len(words))
            for word, count in Counter(words).items():
                self._postings[word].append((i, count))
        self._average = (sum(self._lengths) / len(texts) if texts else 0) or 1

    def search(self, query: str, k: int, allowed: set[int] | None = None) -> list[int]:
        """Return the positions of the best matching texts, best first."""
        scores: dict[int, float] = defaultdict(float)
        total = len(self._lengths)
        for word in set(tokenize(query)):
            matches = self._postings.get(word, [])
            idf = math.log(1 + (total - len(matches) + 0.5) / (len(matches) + 0.5))
            for i, count in matches:
                if allowed is not None and i not in allowed:
                    continue
                norm = _K1 * (1 - _B + _B * self._lengths[i] / self._average)
                scores[i] += idf * count * (_K1 + 1) / (count + norm)
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]
