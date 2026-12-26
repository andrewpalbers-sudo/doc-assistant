"""The index: a vector database (Chroma) plus a keyword index (BM25) over the same chunks.

Files under the index directory:
  chroma/        vectors + metadata (the vector database)
  chunks.jsonl   every chunk, the source of truth for BM25 and for citations
  meta.json      which embedder built the index (mixing embedders silently breaks search)
  sources.json   resolved file path -> doc id of the text last ingested from it, so an edited
                 file's old version can be removed (indexes built before this file have none)
  superseded.json old file name -> replacement file name, from the ingested folders' supersedes.json
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Collection
from pathlib import Path

import numpy as np

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by for from has have how i in is it its of on or our that the this to was "
    "what when where which who why will with you your we do does".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


ID_SCHEME = "name+text-v1"  # bump when doc ids change meaning


class Index:
    def __init__(self, index_dir: Path, embedder, embedder_id: str):
        import chromadb

        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.embedder_id = embedder_id
        self._check_meta()
        self.client = chromadb.PersistentClient(path=str(self.dir / "chroma"))
        self.col = self.client.get_or_create_collection("chunks", metadata={"hnsw:space": "cosine"})
        self.chunks: dict[str, Chunk] = {}
        self._load_chunks()
        self.sources: dict[str, str] = self._load_sources()
        self.superseded: dict[str, str] = self._load_superseded()
        self._bm25 = None
        self._matrix = None  # exact-search cache: (chunk ids, unit-normalized embeddings)

    # ---------- bookkeeping ----------
    def _check_meta(self):
        meta_path = self.dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["embedder"] != self.embedder_id:
                raise RuntimeError(
                    f"Index was built with '{meta['embedder']}' but you are using '{self.embedder_id}'. "
                    "Re-run ingest with --reset."
                )
            if meta.get("ids") != ID_SCHEME:
                raise RuntimeError(
                    "Index was built with an older document-id scheme; re-ingesting would duplicate "
                    "every document. Re-run ingest with --reset."
                )
        else:
            meta_path.write_text(json.dumps({"embedder": self.embedder_id, "ids": ID_SCHEME}))

    def _load_chunks(self):
        path = self.dir / "chunks.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                c = Chunk(**json.loads(line))
                self.chunks[c.chunk_id] = c

    def _load_sources(self) -> dict[str, str]:
        path = self.dir / "sources.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise RuntimeError(f"{path} is not valid JSON ({e}); re-run ingest with --reset.") from e
        if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
            raise RuntimeError(f"{path} must map file paths to doc ids; re-run ingest with --reset.")
        return data

    def _load_superseded(self) -> dict[str, str]:
        path = self.dir / "superseded.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise RuntimeError(f"{path} is not valid JSON ({e}); re-run ingest with --reset.") from e
        if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
            raise RuntimeError(f"{path} must map old file names to new ones; re-run ingest with --reset.")
        return data

    def add_superseded(self, pairs: dict[str, str]) -> None:
        """Record old -> new file-name pairs; a pair for an old name already recorded replaces it."""
        self.superseded.update(pairs)
        self._write_atomic("superseded.json", json.dumps(self.superseded, indent=0, sort_keys=True))

    def _write_atomic(self, name: str, text: str) -> None:
        tmp = self.dir / f"{name}.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.dir / name)

    def paths_for(self, doc_id: str) -> set[str]:
        """Every recorded file path whose current text is this document."""
        return {p for p, d in self.sources.items() if d == doc_id}

    def set_source(self, path: str, doc_id: str | None) -> None:
        """Record that `path` now holds `doc_id`; None forgets the path."""
        if doc_id is None:
            self.sources.pop(path, None)
        else:
            self.sources[path] = doc_id
        self._write_atomic("sources.json", json.dumps(self.sources, indent=0, sort_keys=True))

    def doc_ids(self) -> set[str]:
        return {c.doc_id for c in self.chunks.values()}

    def documents(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.chunks.values():
            out[c.doc_name] = max(out.get(c.doc_name, 0), c.page)
        return out

    def chunk_ids_for(self, allowed_docs: Collection[str] | None) -> set[str] | None:
        """Chunk ids of the allowed documents, matched by file name or doc id; None means no filter.

        An empty collection allows nothing. A string is refused: it would be read letter by letter.
        A file name shared by several documents (same name in different folders) is refused as
        ambiguous, since allowing one would silently allow the others; pass their doc ids instead.
        """
        if allowed_docs is None:
            return None
        if isinstance(allowed_docs, str):
            raise TypeError("allowed_docs must be a collection of document names or ids, not a string")
        allowed = set(allowed_docs)
        ids_by_name: dict[str, set[str]] = {}
        for c in self.chunks.values():
            ids_by_name.setdefault(c.doc_name, set()).add(c.doc_id)
        ambiguous = sorted(n for n in allowed if len(ids_by_name.get(n, ())) > 1 and n not in self.doc_ids())
        if ambiguous:
            raise ValueError(f"document name(s) {ambiguous} match several documents; pass doc ids instead")
        return {cid for cid, c in self.chunks.items() if c.doc_name in allowed or c.doc_id in allowed}

    # ---------- writes ----------
    def add(self, chunks: list[Chunk], batch: int = 128):
        new = [c for c in chunks if c.chunk_id not in self.chunks]
        for i in range(0, len(new), batch):
            part = new[i : i + batch]
            self.col.add(
                ids=[c.chunk_id for c in part],
                embeddings=self.embedder.embed_documents([c.embed_text for c in part]),
                metadatas=[{"doc_name": c.doc_name, "doc_id": c.doc_id, "page": c.page} for c in part],
                documents=[c.text for c in part],
            )
        with (self.dir / "chunks.jsonl").open("a", encoding="utf-8") as f:
            for c in new:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
                self.chunks[c.chunk_id] = c
        self._bm25 = None
        self._matrix = None
        return len(new)

    def remove_doc(self, doc_id: str) -> int:
        """Delete every chunk of one document from the vector and keyword indexes; returns the count."""
        gone = [cid for cid, c in self.chunks.items() if c.doc_id == doc_id]
        if not gone:
            return 0
        self.col.delete(ids=gone)
        for cid in gone:
            del self.chunks[cid]
        lines = (json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in self.chunks.values())
        self._write_atomic("chunks.jsonl", "".join(lines))
        self._bm25 = None
        self._matrix = None
        return len(gone)

    # ---------- reads ----------
    def vector_search(self, query: str, n: int, only: set[str] | None = None) -> list[tuple[str, float]]:
        """Exact cosine search over every stored embedding.

        Chroma's HNSW index is approximate and its build is not repeatable, so the same
        query could rank differently between runs. Exact search is deterministic and fast
        enough for document piles of tens of thousands of chunks. Ties break by chunk id.
        `only` restricts results to those chunk ids before the top n are taken.
        """
        if not self.chunks or only is not None and not only:
            return []
        ids, mat = self._embedding_matrix()
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = mat @ q
        pairs = zip(ids, sims.tolist())
        if only is not None:
            pairs = [(cid, sim) for cid, sim in pairs if cid in only]
        ranked = sorted(pairs, key=lambda x: (-round(x[1], 6), x[0]))
        return ranked[:n]

    def _embedding_matrix(self) -> tuple[list[str], np.ndarray]:
        if self._matrix is None:
            got = self.col.get(include=["embeddings"])
            order = sorted(range(len(got["ids"])), key=lambda i: got["ids"][i])
            ids = [got["ids"][i] for i in order]
            mat = np.asarray([got["embeddings"][i] for i in order], dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._matrix = (ids, mat / norms)
        return self._matrix

    def keyword_search(self, query: str, n: int, only: set[str] | None = None) -> list[tuple[str, float]]:
        """BM25 over every chunk; `only` restricts results to those chunk ids before the top n are taken.

        Term statistics (IDF, average length) still come from the whole index, so filtering never
        changes an allowed chunk's score, only which chunks are returned.
        """
        if not self.chunks or only is not None and not only:
            return []
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._ids = sorted(self.chunks)
            self._bm25 = BM25Okapi([tokenize(self.chunks[i].embed_text) for i in self._ids])
        scores = self._bm25.get_scores(tokenize(query))
        pairs = zip(self._ids, scores)
        if only is not None:
            pairs = [(cid, s) for cid, s in pairs if cid in only]
        ranked = sorted(pairs, key=lambda x: (-round(float(x[1]), 6), x[0]))
        return [(cid, float(s)) for cid, s in ranked[:n] if s > 0]
