"""Turn an uploaded file into chunks: read clean text from it, then split it up."""

import re
import threading
from pathlib import PurePath

import pypdfium2 as pdfium

from app.models import Chunk, Page

# Loading

MARKDOWN = {".md", ".markdown"}
SUPPORTED = {".pdf", ".txt"} | MARKDOWN

# PDFium is not thread-safe, and the API handles uploads in several threads.
_pdfium_lock = threading.Lock()


class DocumentError(ValueError):
    """The file can't be used. The message is safe to show to the user."""


def extension(name: str) -> str:
    return PurePath(name).suffix.lower()


def load_document(name: str, data: bytes) -> list[Page]:
    ext = extension(name)
    if ext not in SUPPORTED:
        raise DocumentError(f"Unsupported file type. Use one of: {', '.join(sorted(SUPPORTED))}")

    pages = _load_pdf(data) if ext == ".pdf" else [Page(_clean(_decode(data)))]
    pages = [page for page in pages if page.text]
    if not pages:
        hint = " Scanned PDFs need OCR first." if ext == ".pdf" else ""
        raise DocumentError(f"No text found in this file.{hint}")
    return pages


def _load_pdf(data: bytes) -> list[Page]:
    with _pdfium_lock:
        try:
            with pdfium.PdfDocument(data) as pdf:
                return [Page(_clean(_page_text(page)), i) for i, page in enumerate(pdf, 1)]
        except pdfium.PdfiumError as e:
            if e.err_code == pdfium.raw.FPDF_ERR_PASSWORD:
                raise DocumentError("This PDF is password protected.") from e
            raise DocumentError("This PDF could not be read. It may be damaged.") from e


def _page_text(page: pdfium.PdfPage) -> str:
    text = page.get_textpage().get_text_range().replace("\r\n", "\n")
    # PDFium marks a word that was hyphenated across two lines. Join the halves.
    return re.sub("[\ufffe\x02]\\n?", "", text)


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _clean(text: str) -> str:
    # PDF text can hold lone surrogates and control characters that the database rejects.
    text = text.encode("utf-8", "ignore").decode("utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# Chunking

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
