"""Split pages into overlapping chunks that never cross a page boundary.

Why these choices:
- Chunks stay inside one page so every chunk has exactly one page to cite.
- We pack whole paragraphs up to ~chunk_words, so chunks end at natural breaks.
- A short overlap carries context (like a section heading) into the next chunk.
- Each chunk is prefixed with its document name, so a query like
  "Acme refund policy" can match on the file name too ("contextual chunking").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .loaders import Page


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    page: int
    text: str          # the original passage, shown to users and the LLM
    embed_text: str    # what gets embedded / keyword-indexed (adds the doc title)

    def to_dict(self) -> dict:
        return asdict(self)


def _paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out = []
    for p in paras:  # break very long paragraphs (PDF text often has none) at sentences
        words = p.split()
        if len(words) <= 400:
            out.append(p)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", p)
        buf: list[str] = []
        for s in sentences:
            buf.append(s)
            if sum(len(x.split()) for x in buf) >= 200:
                out.append(" ".join(buf))
                buf = []
        if buf:
            out.append(" ".join(buf))
    return out


def chunk_page(page: Page, chunk_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_len = 0

    def flush():
        nonlocal cur, cur_len
        if not cur:
            return
        text = "\n\n".join(cur)
        i = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{page.doc_id}:p{page.page}:c{i}",
                doc_id=page.doc_id,
                doc_name=page.doc_name,
                page=page.page,
                text=text,
                embed_text=f"Document: {page.doc_name}\n{text}",
            )
        )
        tail = " ".join(text.split()[-overlap_words:]) if overlap_words else ""
        cur, cur_len = ([tail], len(tail.split())) if tail else ([], 0)

    for para in _paragraphs(page.text):
        n = len(para.split())
        if cur_len and cur_len + n > chunk_words:
            flush()
        cur.append(para)
        cur_len += n
    # avoid emitting a chunk that is only the overlap tail of the previous one
    if cur and not (chunks and cur_len <= overlap_words and len(cur) == 1):
        flush()
    return chunks
