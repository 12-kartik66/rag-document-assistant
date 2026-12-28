"""Data types passed between the stages of the pipeline."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Page:
    text: str
    number: int | None = None  # None for formats without pages


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    page: int | None = None
    heading: str = ""
    position: int = 0  # order within the document

    @property
    def content(self) -> str:
        """The text that is embedded, searched, ranked and shown to the LLM."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text

    @property
    def location(self) -> str:
        return f"{self.source}, page {self.page}" if self.page is not None else self.source


@dataclass(frozen=True)
class Source:
    """A passage cited in an answer. `number` matches the [n] marker in the text."""

    number: int
    source: str
    page: int | None
    heading: str
    text: str


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
