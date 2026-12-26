"""Glue: build the index from a folder, and answer questions against it."""
from __future__ import annotations

import shutil
from collections.abc import Collection
from pathlib import Path

from .chunking import chunk_page
from .config import Settings
from .embeddings import get_embedder
from .loaders import iter_files, load_file
from .retrieve import Reranker, retrieve, retrieve_multi
from .rewrite import needs_rewrite, rewrite_queries
from .store import Index
from .superseded import load_pairs_file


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

    @property
    def superseded(self) -> dict[str, str]:
        """Old file name -> replacement file name, as recorded by ingest."""
        return self.index.superseded

    def ingest(self, root: Path, log=print) -> dict:
        """Index every supported file under `root`; a malformed `supersedes.json` raises SupersedeError first."""
        pairs = load_pairs_file(Path(root))  # before any document is read
        if pairs:
            self.index.add_superseded(pairs)
            log(f"  recorded {len(pairs)} superseded document pair(s)")
        known = self.index.doc_ids()
        stats = {"files": 0, "skipped": 0, "failed": 0, "pages": 0, "chunks": 0}
        for path in iter_files(Path(root)):
            try:
                pages = load_file(path)  # ids come from the text, so load before the skip check
                legacy = bool(pages) and pages[0].doc_id in known and not self.index.paths_for(pages[0].doc_id)
                if pages and pages[0].doc_id in known:
                    stats["skipped"] += 1
                    self._replace_source(path, pages[0].doc_id, legacy, known, log)
                    continue
                chunks = [c for p in pages for c in chunk_page(p, self.s.chunk_words, self.s.overlap_words)]
                added = self.index.add(chunks)
                if pages:
                    known.add(pages[0].doc_id)
                    self._replace_source(path, pages[0].doc_id, False, known, log)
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

    def prune(self, root: Path, log=print) -> int:
        """Forget recorded paths under `root` that no longer exist; returns the chunks removed.

        Run it after ingesting `root`, so a moved file is recorded under its new path first. A path that
        still exists is kept even if it failed to load. A doc id's chunks go only when no recorded path
        holds that text any more. Paths outside `root`, and documents with no recorded path, are untouched.
        """
        base = Path(root).resolve()
        removed = 0
        for src in sorted(self.index.sources):
            path = Path(src)
            if not path.is_relative_to(base) or path.exists():
                continue
            doc_id = self.index.sources[src]
            self.index.set_source(src, None)
            gone = 0 if self.index.paths_for(doc_id) else self.index.remove_doc(doc_id)
            removed += gone
            kept = "" if gone else " (its text is still held by another file)"
            log(f"  - pruned {path.name}: {gone} chunks removed{kept}")
        return removed

    def _replace_source(self, path: Path, doc_id: str, legacy: bool, known: set[str], log) -> None:
        """Record that `path` now holds `doc_id`, and drop the text it held before if no other path has it.

        A document from an index built before paths were recorded (`legacy`) is never given a path,
        so it can never be removed by an edit; `--reset` rebuilds such an index.
        """
        src = str(path.resolve())
        old = self.index.sources.get(src)
        if old is not None and old != doc_id and not self.index.paths_for(old) - {src}:
            removed = self.index.remove_doc(old)
            known.discard(old)
            if removed:
                log(f"  - {path.name}: removed {removed} chunks of its earlier version")
        if old != doc_id or legacy:
            self.index.set_source(src, None if legacy else doc_id)

    def search(self, question: str, top_k: int | None = None, client=None, mode: str = "hybrid",
               allowed_docs: Collection[str] | None = None):
        """Retrieve passages; `allowed_docs` (file names or doc ids) limits the search to those documents."""
        k = top_k or self.s.top_k
        if mode != "hybrid":  # ablation: one retriever on the original question, no rewrite
            return retrieve(self.index, question, k, self.s.candidates, self.reranker, mode=mode,
                            allowed_docs=allowed_docs)
        queries = self.search_queries(question, client)
        if len(queries) == 1:  # no rewrite: the original single-query path, unchanged
            return retrieve(self.index, question, k, self.s.candidates, self.reranker, allowed_docs=allowed_docs)
        return retrieve_multi(self.index, queries, k, self.s.candidates, self.reranker, allowed_docs=allowed_docs)

    def search_queries(self, question: str, client=None) -> list[str]:
        """The question itself, plus LLM rewrites when DOCQA_REWRITE is on and the question is short."""
        if not (self.s.rewrite and needs_rewrite(question, self.s.rewrite_max_words)):
            return [question]
        return [question] + rewrite_queries(question, self.s.llm_model, client=client)

    def ask(self, question: str, client=None, allowed_docs: Collection[str] | None = None):
        """Answer from the index; with `allowed_docs`, only those documents can be retrieved or cited."""
        from .answer import answer

        hits = self.search(question, client=client, allowed_docs=allowed_docs)
        return answer(question, hits, self.s.llm_model, client=client, superseded=self.superseded)
