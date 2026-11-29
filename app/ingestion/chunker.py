import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_FENCE_RE = re.compile(r"^\s{0,3}(```|~~~)")


def _markdown_sections(text: str) -> list:
    sections = []
    heading = ""
    buffer = []
    in_fence = False
    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        # Lines starting with "#" inside fenced code (e.g. shell comments) are not headings.
        if not in_fence and _HEADING_RE.match(line):
            if buffer:
                sections.append((heading, "\n".join(buffer)))
                buffer = []
            heading = line.strip()
        buffer.append(line)
    if buffer:
        sections.append((heading, "\n".join(buffer)))
    return sections


def chunk_documents(pages: list[dict], chunk_size: int = 500, chunk_overlap: int = 50) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = []
    for page in pages:
        content = page["content"]
        source = str(page["metadata"].get("source", "")).lower()
        if source.endswith((".md", ".markdown")):
            sections = _markdown_sections(content)
        else:
            sections = [("", content)]

        for heading, section in sections:
            for chunk_text in splitter.split_text(section):
                text = chunk_text.strip()
                if not text:
                    continue
                # The first chunk of a section already starts with its heading line;
                # only prepend it to the following chunks so it isn't duplicated.
                if heading and not text.startswith(heading):
                    text = f"{heading}\n{text}"
                metadata = dict(page["metadata"])
                if heading:
                    metadata["heading"] = heading.lstrip("#").strip()
                chunks.append({
                    "content": text,
                    "metadata": metadata
                })
    return chunks
