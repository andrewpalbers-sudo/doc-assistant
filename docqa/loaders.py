"""Turn files into pages of plain text, keeping page numbers so answers can cite them.

Supported: .pdf (real page numbers), .docx, .txt, .md, .html/.htm.
For formats without pages, every ~3,000 characters counts as one "page" so citations
still point somewhere a person can find.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}
PSEUDO_PAGE_CHARS = 3000


@dataclass
class Page:
    doc_id: str      # stable hash of file name + extracted text (ignores file timestamps)
    doc_name: str    # file name shown in citations
    page: int        # 1-based
    text: str


def file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def text_hash(name: str, pages: list[str]) -> str:
    """Id from file name plus extracted text: re-saving a PDF or DOCX (new timestamps) keeps
    the id, and two files with identical text stay separate so each can be cited."""
    return hashlib.sha1("\f".join([name, *pages]).encode("utf-8")).hexdigest()[:12]


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_pseudo_pages(text: str) -> list[str]:
    """Split long text on paragraph breaks into roughly page-sized pieces."""
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    pages, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > PSEUDO_PAGE_CHARS:
            pages.append(cur)
            cur = ""
        cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        pages.append(cur)
    return pages or [""]


def _read_pdf(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(pg.extract_text() or "") for pg in reader.pages]


def _read_docx(path: Path) -> list[str]:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:  # tables hold a lot of policy detail; keep them as pipe rows
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return _split_pseudo_pages("\n\n".join(parts))


def _read_html(path: Path) -> list[str]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text("\n")
    return _split_pseudo_pages(text)


def _read_text(path: Path) -> list[str]:
    return _split_pseudo_pages(path.read_text(encoding="utf-8", errors="replace"))


def load_file(path: Path) -> list[Page]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        raw = _read_pdf(path)
    elif ext == ".docx":
        raw = _read_docx(path)
    elif ext in {".html", ".htm"}:
        raw = _read_html(path)
    elif ext in {".txt", ".md"}:
        raw = _read_text(path)
    else:
        raise ValueError(f"Unsupported file type: {path.name}")
    doc_id = text_hash(path.name, [_clean(t) for t in raw])
    return [Page(doc_id, path.name, i + 1, _clean(t)) for i, t in enumerate(raw) if _clean(t)]


def iter_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        if root.suffix.lower() in SUPPORTED:
            yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith("~$"):
            yield p
