"""The index: a vector database (Chroma) plus a keyword index (BM25) over the same chunks.

Files under the index directory:
  chroma/        vectors + metadata (the vector database)
  chunks.jsonl   every chunk, the source of truth for BM25 and for citations
  meta.json      which embedder built the index (mixing embedders silently breaks search)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by for from has have how i in is it its of on or our that the this to was "
    "what when where which who why will with you your we do does".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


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
        self._bm25 = None

    # ---------- bookkeeping ----------
    def _check_meta(self):
        meta_path = self.dir / "meta.json"
        if meta_path.exists():
            built_with = json.loads(meta_path.read_text())["embedder"]
            if built_with != self.embedder_id:
                raise RuntimeError(
                    f"Index was built with '{built_with}' but you are using '{self.embedder_id}'. "
                    "Re-run ingest with --reset."
                )
        else:
            meta_path.write_text(json.dumps({"embedder": self.embedder_id}))

    def _load_chunks(self):
        path = self.dir / "chunks.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                c = Chunk(**json.loads(line))
                self.chunks[c.chunk_id] = c

    def doc_ids(self) -> set[str]:
        return {c.doc_id for c in self.chunks.values()}

    def documents(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.chunks.values():
            out[c.doc_name] = max(out.get(c.doc_name, 0), c.page)
        return out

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
        return len(new)

    # ---------- reads ----------
    def vector_search(self, query: str, n: int) -> list[tuple[str, float]]:
        if not self.chunks:
            return []
        res = self.col.query(query_embeddings=[self.embedder.embed_query(query)], n_results=min(n, len(self.chunks)))
        # Chroma returns cosine distance; convert to similarity
        return [(cid, 1.0 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def keyword_search(self, query: str, n: int) -> list[tuple[str, float]]:
        if not self.chunks:
            return []
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._ids = list(self.chunks)
            self._bm25 = BM25Okapi([tokenize(self.chunks[i].embed_text) for i in self._ids])
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self._ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(s)) for cid, s in ranked[:n] if s > 0]
