"""Turn the bytes of an uploaded file into pages of clean text."""

import re
import threading
from pathlib import PurePath

import pypdfium2 as pdfium

from app.models import Page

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
