"""Glue: build the index from a folder, and answer questions against it."""
from __future__ import annotations

import shutil
from pathlib import Path

from .chunking import chunk_page
from .config import Settings
from .embeddings import get_embedder
from .loaders import iter_files, load_file
from .retrieve import Reranker, retrieve
from .store import Index


class Assistant:
    def __init__(self, settings: Settings, reset: bool = False):
        self.s = settings
        if reset and settings.index_dir.exists():
            shutil.rmtree(settings.index_dir)
        embedder = get_embedder(settings.embedder, settings.embed_model)
        embedder_id = "hash" if settings.embedder == "hash" else f"fastembed:{settings.embed_model}"
        self.index = Index(settings.index_dir, embedder, embedder_id)
        self._reranker = None

    @property
    def reranker(self):
        if self.s.rerank and self.s.embedder != "hash" and self._reranker is None:
            self._reranker = Reranker(self.s.rerank_model)
        return self._reranker

    def ingest(self, root: Path, log=print) -> dict:
        known = self.index.doc_ids()
        stats = {"files": 0, "skipped": 0, "failed": 0, "pages": 0, "chunks": 0}
        for path in iter_files(Path(root)):
            try:
                pages = load_file(path)  # ids come from the text, so load before the skip check
                if pages and pages[0].doc_id in known:
                    stats["skipped"] += 1
                    continue
                chunks = [c for p in pages for c in chunk_page(p, self.s.chunk_words, self.s.overlap_words)]
                added = self.index.add(chunks)
                stats["files"] += 1
                stats["pages"] += len(pages)
                stats["chunks"] += added
                log(f"  + {path.name}: {len(pages)} pages, {added} chunks")
                if not pages:
                    log(f"    ! no text found in {path.name} (scanned PDF? needs OCR)")
            except Exception as e:  # one bad file must not stop the batch
                stats["failed"] += 1
                log(f"  ! failed {path.name}: {e}")
        return stats

    def search(self, question: str, top_k: int | None = None, mode: str = "hybrid"):
        return retrieve(self.index, question, top_k or self.s.top_k, self.s.candidates, self.reranker, mode=mode)

    def ask(self, question: str, client=None):
        from .answer import answer

        return answer(question, self.search(question), self.s.llm_model, client=client)
