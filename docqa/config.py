"""Settings, read from environment variables (or a .env file) with sensible defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader so we don't need python-dotenv. Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path.cwd() / ".env")


@dataclass
class Settings:
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("DOCQA_INDEX_DIR", "data/index")))
    # "fastembed" = real local embeddings (BAAI/bge-small-en-v1.5). "hash" = offline toy embedder for tests.
    embedder: str = field(default_factory=lambda: os.getenv("DOCQA_EMBEDDER", "fastembed"))
    embed_model: str = field(default_factory=lambda: os.getenv("DOCQA_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    rerank: bool = field(default_factory=lambda: os.getenv("DOCQA_RERANK", "1") == "1")
    rerank_model: str = field(default_factory=lambda: os.getenv("DOCQA_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"))
    llm_model: str = field(default_factory=lambda: os.getenv("DOCQA_LLM_MODEL", "claude-sonnet-5-5"))
    # Query rewriting (off by default): short questions become 2-3 LLM-written queries fused with RRF.
    rewrite: bool = field(default_factory=lambda: os.getenv("DOCQA_REWRITE", "0") == "1")
    rewrite_max_words: int = field(default_factory=lambda: int(os.getenv("DOCQA_REWRITE_MAX_WORDS", "6")))
    chunk_words: int = field(default_factory=lambda: int(os.getenv("DOCQA_CHUNK_WORDS", "220")))
    overlap_words: int = field(default_factory=lambda: int(os.getenv("DOCQA_OVERLAP_WORDS", "40")))
    candidates: int = 30  # pulled from each retriever before fusion
    top_k: int = 6        # passages handed to the LLM


def get_settings() -> Settings:
    return Settings()
