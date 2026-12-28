"""Settings, read from the environment (and .env) when from_env() is called."""

import os
from dataclasses import dataclass, fields

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    eval_model: str = "openai/gpt-oss-20b"
    llm_temperature: float = 0.0
    llm_timeout: int = 60
    llm_max_retries: int = 2

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chroma_persist_dir: str = "./data/chroma_db"

    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_k: int = 8
    retrieval_fetch_multiplier: int = 3
    max_context_chars: int = 18000

    max_upload_mb: int = 50
    max_chunks_per_document: int = 10000

    def __post_init__(self):
        if not 0 <= self.chunk_overlap < self.chunk_size // 2:
            raise ValueError("CHUNK_OVERLAP must be at least 0 and less than half of CHUNK_SIZE")

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        """Each field is read from the variable with the same name in upper case."""
        load_dotenv()
        values = {}
        for field in fields(cls):
            raw = os.getenv(field.name.upper(), "").strip()
            if not raw:
                continue
            try:
                values[field.name] = field.type(raw)
            except ValueError:
                raise ValueError(
                    f"{field.name.upper()} must be a {field.type.__name__}, got {raw!r}"
                ) from None
        return cls(**{**values, **overrides})
