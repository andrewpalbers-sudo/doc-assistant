"""Hybrid retrieval: vector search + keyword search, fused, then optionally reranked.

Why hybrid: embeddings catch meaning ("money back" ~ "refund"), BM25 catches exact terms
(policy numbers, product names, "Section 4.2"). Each misses what the other finds.

Reciprocal rank fusion (RRF): score = sum over retrievers of 1 / (k + rank).
It only uses ranks, so we never have to compare cosine scores with BM25 scores.

Reranking: a cross-encoder reads the question and each passage *together* and scores
relevance directly. Slower than embeddings, so it only re-orders the top candidates.

Modes (for ablation, `eval --ablate`): "hybrid" (default), "vector" or "keyword" alone. A single
retriever's ranking is kept as is; its score is the same 1/(k + rank) RRF would give it.

Access control: `allowed_docs` (file names or doc ids) filters both retrievers before their top
candidates are taken, so a disallowed passage can never reach fusion, the reranker, the prompt or a
citation, and allowed passages still fill the candidate list. None means no filter; empty means none.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from .chunking import Chunk
from .store import Index

MODES = ("vector", "keyword", "hybrid")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    vector_rank: int | None
    keyword_rank: int | None


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class Reranker:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model_name)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        scores = list(self.model.rerank(query, [h.chunk.text for h in hits]))
        for h, s in zip(hits, scores):
            h.score = float(s)
        return sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))


def _single(index: Index, query: str, mode: str, candidates: int, only: set[str] | None = None) -> list[Hit]:
    """Hits from one retriever only, in its own order."""
    search = index.vector_search if mode == "vector" else index.keyword_search
    ids = [cid for cid, _ in search(query, candidates, only)]
    scores = rrf([ids])
    hits = []
    for rank, cid in enumerate(ids, start=1):
        vrank, krank = (rank, None) if mode == "vector" else (None, rank)
        hits.append(Hit(index.chunks[cid], scores[cid], vrank, krank))
    return hits


def retrieve(index: Index, query: str, top_k: int = 6, candidates: int = 30, reranker: Reranker | None = None,
             mode: str = "hybrid", allowed_docs: Collection[str] | None = None) -> list[Hit]:
    if mode not in MODES:
        raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {MODES}")
    only = index.chunk_ids_for(allowed_docs)
    if mode != "hybrid":
        hits = _single(index, query, mode, candidates, only)
        if reranker and hits:
            hits = reranker.rerank(query, hits[: max(top_k * 3, 15)])
        return hits[:top_k]
    vec = [cid for cid, _ in index.vector_search(query, candidates, only)]
    kw = [cid for cid, _ in index.keyword_search(query, candidates, only)]
    fused = rrf([vec, kw])
    order = sorted(fused, key=lambda cid: (-round(fused[cid], 9), cid))  # ties break by chunk id
    vrank = {cid: i + 1 for i, cid in enumerate(vec)}
    krank = {cid: i + 1 for i, cid in enumerate(kw)}
    hits = [Hit(index.chunks[cid], fused[cid], vrank.get(cid), krank.get(cid)) for cid in order]
    if reranker and hits:
        hits = reranker.rerank(query, hits[: max(top_k * 3, 15)])
    return hits[:top_k]


def _best_ranks(rankings: list[list[str]]) -> dict[str, int]:
    best: dict[str, int] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            best[cid] = min(rank, best.get(cid, rank))
    return best


def retrieve_multi(index: Index, queries: list[str], top_k: int = 6, candidates: int = 30,
                   reranker: Reranker | None = None, allowed_docs: Collection[str] | None = None) -> list[Hit]:
    """Retrieve for several queries and fuse all their vector and keyword rankings with RRF.

    queries[0] is the user's own question; the reranker scores against it. A Hit's
    vector_rank / keyword_rank is its best rank across the queries.
    """
    only = index.chunk_ids_for(allowed_docs)
    vecs = [[cid for cid, _ in index.vector_search(q, candidates, only)] for q in queries]
    kws = [[cid for cid, _ in index.keyword_search(q, candidates, only)] for q in queries]
    fused = rrf(vecs + kws)
    order = sorted(fused, key=lambda cid: (-round(fused[cid], 9), cid))  # ties break by chunk id
    vrank, krank = _best_ranks(vecs), _best_ranks(kws)
    hits = [Hit(index.chunks[cid], fused[cid], vrank.get(cid), krank.get(cid)) for cid in order]
    if reranker and hits:
        hits = reranker.rerank(queries[0], hits[: max(top_k * 3, 15)])
    return hits[:top_k]
