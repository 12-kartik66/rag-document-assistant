"""Split pages into overlapping chunks that keep their page and section heading."""

import re

from app.ingestion.loader import MARKDOWN, extension
from app.models import Chunk, Page

_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_BREAKS = ("\n\n", "\n", ". ", " ")  # best place to cut first


def chunk_pages(pages: list[Page], source: str, size: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks = []
    for page in pages:
        sections = [("", page.text)]
        if extension(source) in MARKDOWN:
            # A file with nothing but headings has no sections; index it as plain text.
            sections = markdown_sections(page.text) or sections
        for heading, body in sections:
            for text in split_text(body, size, overlap):
                chunks.append(Chunk(text, source, page.number, heading, len(chunks)))
    return chunks


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Cut text into pieces of at most `size` characters, preferring natural breaks."""
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = _find_break(text, start + size // 2, end)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end == len(text):
            break
        # Step back for the overlap, then forward to the start of a word. `end` is past
        # the middle of the window and overlap is under half, so this always advances.
        start = end - overlap
        if start > 0 and not text[start - 1].isspace():
            space = re.compile(r"\s").search(text, start, end)
            start = space.end() if space else end
    return pieces


def _find_break(text: str, low: int, high: int) -> int:
    for separator in _BREAKS:
        at = text.rfind(separator, low, high)
        if at != -1:
            return at + len(separator)
    return high


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs, e.g. ("Guide > Setup", "Install ...")."""
    sections = []
    path: list[tuple[int, str]] = []
    body: list[str] = []
    fence = ""

    def flush():
        content = "\n".join(body).strip()
        if content:
            sections.append((" > ".join(title for _, title in path), content))
        body.clear()

    for line in text.splitlines():
        marker = _FENCE.match(line)
        if marker:
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence):
                fence = ""
        # "# comment" inside a code block is not a heading.
        heading = None if fence or marker else _HEADING.match(line)
        if heading:
            flush()
            level = len(heading[1])
            path = [item for item in path if item[0] < level] + [(level, heading[2])]
        else:
            body.append(line)
    flush()
    return sections
