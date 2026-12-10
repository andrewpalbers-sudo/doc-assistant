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


def _is_table(block: str) -> bool:
    """A table block from the loaders: two or more lines, every one a ' | ' row."""
    lines = block.split("\n")
    return len(lines) > 1 and all(" | " in line for line in lines)


def _split_table(block: str, max_words: int = 200) -> list[str]:
    """Split a long table between rows, never inside one, so each row stays one line."""
    out: list[str] = []
    buf: list[str] = []
    for line in block.split("\n"):
        if buf and sum(len(x.split()) for x in buf) + len(line.split()) > max_words:
            out.append("\n".join(buf))
            buf = []
        buf.append(line)
    if buf:
        out.append("\n".join(buf))
    return out


def _overlap_tail(paras: list[str], overlap_words: int) -> str:
    """Context carried into the next chunk: about overlap_words words from the end of paras.
    Lines holding ' | ' (table rows) are kept whole and on their own line, so no line ever
    mixes cells from different rows or a row with prose; other text keeps its last words."""
    lines = [ln for p in paras for ln in p.split("\n") if ln.strip()]
    parts: list[tuple[bool, str]] = []  # (is_row, text), newest first
    used = 0
    for line in reversed(lines):
        if used >= overlap_words:
            break
        n = len(line.split())
        if " | " in line:
            if used and used + n > overlap_words:
                break
            parts.append((True, line))
            used += n
            continue
        take = line.split()[-(overlap_words - used):]
        parts.append((False, " ".join(take)))
        used += len(take)
        if len(take) < n or used >= overlap_words:
            break
    out: list[str] = []
    for is_row, text in reversed(parts):
        if out and not is_row and not out[-1][0]:
            out[-1] = (False, out[-1][1] + " " + text)  # prose runs join like the old tail
        else:
            out.append((is_row, text))
    return "\n".join(text for _, text in out)


def _paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out = []
    for p in paras:  # break very long paragraphs (PDF text often has none) at sentences
        words = p.split()
        if len(words) <= 400:
            out.append(p)
            continue
        if _is_table(p):
            out.extend(_split_table(p))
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
    only_tail = False  # cur holds nothing but the previous chunk's overlap

    def flush():
        nonlocal cur, cur_len, only_tail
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
        tail = _overlap_tail(cur, overlap_words) if overlap_words else ""
        cur, cur_len = ([tail], len(tail.split())) if tail else ([], 0)
        only_tail = bool(tail)

    for para in _paragraphs(page.text):
        n = len(para.split())
        if cur_len and cur_len + n > chunk_words:
            flush()
        cur.append(para)
        cur_len += n
        only_tail = False
    # avoid emitting a chunk that is only the overlap tail of the previous one
    if cur and not only_tail:
        flush()
    return chunks
