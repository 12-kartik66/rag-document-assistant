import io
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import make_pdf
from pypdf import PdfReader, PdfWriter

from app.ingestion.chunker import chunk_pages, markdown_sections, split_text
from app.ingestion.loader import DocumentError, load_document
from app.models import Page


def encrypted_pdf(password):
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf("Secret plans"))))
    writer.encrypt(user_password=password, owner_password="owner", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_pdf_pages_keep_their_numbers_and_blank_pages_are_skipped():
    pages = load_document("a.PDF", make_pdf("First page", "", "Third page"))
    assert pages == [Page("First page", 1), Page("Third page", 3)]


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("a.docx", b"x", "Unsupported"),
        ("noextension", b"x", "Unsupported"),
        ("a.txt", b"  \n ", "No text"),
        ("a.pdf", make_pdf(""), "OCR"),
        ("a.pdf", b"not a pdf", "damaged"),
        ("a.pdf", b"", "damaged"),
    ],
)
def test_unusable_files_are_rejected(name, data, message):
    with pytest.raises(DocumentError, match=message):
        load_document(name, data)


def test_password_protected_pdf():
    with pytest.raises(DocumentError, match="password"):
        load_document("a.pdf", encrypted_pdf("hunter2"))
    assert load_document("a.pdf", encrypted_pdf(""))[0].text == "Secret plans"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_text_encodings(encoding):
    assert load_document("a.txt", "Café résumé".encode(encoding))[0].text == "Café résumé"


def test_control_characters_are_removed():
    assert load_document("a.txt", b"a\x00b\r\nc")[0].text == "a b\nc"


def test_split_text_respects_size_and_loses_nothing():
    words = [f"word{i}" for i in range(500)]
    pieces = split_text(" ".join(words), 200, 40)
    assert all(len(piece) <= 200 for piece in pieces)
    assert set(" ".join(pieces).split()) == set(words)
    # Each piece starts with words from the end of the one before.
    assert all(b.split()[0] in a.split() for a, b in zip(pieces, pieces[1:]))


def test_split_text_without_any_breaks():
    text = "".join(chr(0x4E00 + i) for i in range(1000))
    pieces = split_text(text, 100, 20)
    assert all(len(piece) <= 100 for piece in pieces)
    assert set("".join(pieces)) == set(text)


def test_split_text_prefers_paragraphs():
    assert split_text("a" * 70 + "\n\n" + "b" * 60, 100, 0) == ["a" * 70, "b" * 60]


def test_markdown_heading_paths():
    text = "Intro\n# Guide\n## Setup\nInstall it.\n### Windows\nUse pip.\n## Usage\nRun it."
    assert markdown_sections(text) == [
        ("", "Intro"),
        ("Guide > Setup", "Install it."),
        ("Guide > Setup > Windows", "Use pip."),
        ("Guide > Usage", "Run it."),
    ]


def test_comments_in_code_blocks_are_not_headings():
    text = "# Setup\n```bash\n# install\npip install x\n```\nDone."
    assert [heading for heading, _ in markdown_sections(text)] == ["Setup"]


def test_chunks_carry_their_origin():
    chunks = chunk_pages([Page("# Top\nBody", None)], "a.md")
    assert (chunks[0].heading, chunks[0].text, chunks[0].content) == ("Top", "Body", "Top\nBody")
    chunks = chunk_pages([Page("# not a heading", 1), Page("two", 2)], "a.pdf")
    assert [(c.page, c.position, c.heading) for c in chunks] == [(1, 0, ""), (2, 1, "")]


def test_markdown_with_only_headings_is_still_indexed():
    assert chunk_pages([Page("# One\n# Two")], "a.md")[0].text == "# One\n# Two"


def test_pdfs_can_be_read_from_several_threads():
    data = make_pdf(*(f"Page {i}" for i in range(20)))
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: load_document("a.pdf", data), range(40)))
    assert all(len(pages) == 20 and pages[19].text == "Page 19" for pages in results)
