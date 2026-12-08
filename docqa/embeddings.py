"""Embedders turn text into vectors. Similar meaning -> nearby vectors.

FastEmbedder: real model (BAAI/bge-small-en-v1.5, 384 dims), runs locally on CPU via ONNX,
              free, no API key. Downloads ~130 MB the first time.
HashEmbedder: a toy bag-of-words hasher with no download. Only for tests and offline demos;
              it matches words, not meaning.
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = re.findall(r"[a-z0-9]+", text.lower())
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FastEmbedder:
    # bge models retrieve better when the query carries this instruction prefix
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self.model.embed(["probe"]))))
        self._prefix = self.QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts, batch_size=64)]

    def embed_query(self, text):
        return next(iter(self.model.embed([self._prefix + text]))).tolist()


def get_embedder(kind: str, model_name: str) -> Embedder:
    if kind == "hash":
        return HashEmbedder()
    if kind == "fastembed":
        return FastEmbedder(model_name)
    raise ValueError(f"Unknown embedder: {kind}")
