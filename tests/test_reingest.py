"""T15: re-ingesting an edited file replaces its old chunks, and never removes too much."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa.config import Settings  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402

OLD = "Refunds are accepted within 30 days of purchase with a receipt."
NEW = "Refunds are accepted within 45 days of purchase with a receipt."
QUERY = "refund days purchase receipt"


def _quiet(*_):
    pass


def _assistant(index_dir: Path) -> Assistant:
    return Assistant(Settings(index_dir=index_dir, embedder="hash", rerank=False))


FILLER = [
    "The office is closed on public holidays.",
    "Parking permits are renewed every January.",
    "Printer toner is stored in the supply room.",
    "Visitors sign in at the front desk.",
]


def _corpus(tmp_path: Path) -> Path:
    """A corpus folder with unrelated filler files, so BM25 gives the policy terms a positive weight."""
    corpus = tmp_path / "docs"
    for i, text in enumerate(FILLER):
        _write(corpus / "filler" / f"note{i}.txt", text)
    return corpus


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _texts(a: Assistant, mode: str) -> list[str]:
    search = a.index.vector_search if mode == "vector" else a.index.keyword_search
    return [a.index.chunks[cid].text for cid, _ in search(QUERY, 50)]


def _has(a: Assistant, phrase: str) -> dict[str, bool]:
    return {m: any(phrase in t for t in _texts(a, m)) for m in ("vector", "keyword")}


def _chunk_ids(a: Assistant, doc_name: str, phrase: str) -> set[str]:
    return {cid for cid, c in a.index.chunks.items() if c.doc_name == doc_name and phrase in c.text}


def _doc_ids(a: Assistant, phrase: str) -> set[str]:
    return {c.doc_id for c in a.index.chunks.values() if phrase in c.text}


def _search_texts(a: Assistant) -> list[str]:
    return [h.chunk.text for h in a.search(QUERY, top_k=10)]


def test_edit_replaces_old_chunks(tmp_path):  # (1) and (2)
    corpus = _corpus(tmp_path)
    _write(corpus / "policy.txt", OLD)
    a = _assistant(tmp_path / "idx")
    a.ingest(corpus, log=_quiet)
    _write(corpus / "policy.txt", NEW)
    stats = a.ingest(corpus, log=_quiet)
    assert stats["files"] == 1 and stats["failed"] == 0
    for b in (a, _assistant(tmp_path / "idx")):  # (2): same after reopening
        assert _has(b, "30 days") == {"vector": False, "keyword": False}
        assert _has(b, "45 days") == {"vector": True, "keyword": True}
        assert any("45 days" in t for t in _search_texts(b))
        assert not any("30 days" in t for t in _search_texts(b))
        assert len({c.doc_id for c in b.index.chunks.values() if c.doc_name == "policy.txt"}) == 1
        assert len(b.index.col.get()["ids"]) == len(b.index.chunks)


def test_unchanged_reingest_is_skipped_and_keeps_ids(tmp_path):  # (3)
    corpus = _corpus(tmp_path)
    _write(corpus / "policy.txt", OLD)
    a = _assistant(tmp_path / "idx")
    a.ingest(corpus, log=_quiet)
    before = set(a.index.chunks)
    stats = a.ingest(corpus, log=_quiet)
    assert stats["skipped"] == 1 + len(FILLER) and stats["files"] == 0
    assert set(a.index.chunks) == before
    assert set(_assistant(tmp_path / "idx").index.chunks) == before


def test_same_name_other_folder_is_untouched(tmp_path):  # (4)
    corpus = _corpus(tmp_path)
    _write(corpus / "a" / "policy.txt", OLD)
    _write(corpus / "b" / "policy.txt", "Exchanges are accepted within 60 days of purchase.")
    a = _assistant(tmp_path / "idx")
    a.ingest(corpus, log=_quiet)
    b_ids = _chunk_ids(a, "policy.txt", "60 days")
    assert b_ids and _chunk_ids(a, "policy.txt", "30 days")
    _write(corpus / "a" / "policy.txt", NEW)
    a.ingest(corpus, log=_quiet)
    for b in (a, _assistant(tmp_path / "idx")):
        assert _chunk_ids(b, "policy.txt", "60 days") == b_ids
        assert _chunk_ids(b, "policy.txt", "45 days")
        assert not _chunk_ids(b, "policy.txt", "30 days")


def test_failed_load_keeps_old_chunks(tmp_path, monkeypatch):  # (5)
    corpus = _corpus(tmp_path)
    _write(corpus / "policy.txt", OLD)
    a = _assistant(tmp_path / "idx")
    a.ingest(corpus, log=_quiet)
    before = set(a.index.chunks)
    _write(corpus / "policy.txt", NEW)

    from docqa import pipeline

    real_load = pipeline.load_file

    def boom(path):
        if path.name == "policy.txt":
            raise ValueError("corrupt file")
        return real_load(path)

    monkeypatch.setattr("docqa.pipeline.load_file", boom)
    stats = a.ingest(corpus, log=_quiet)
    assert stats["failed"] == 1
    for b in (a, _assistant(tmp_path / "idx")):
        assert set(b.index.chunks) == before
        assert _has(b, "30 days") == {"vector": True, "keyword": True}


def _recorded(a: Assistant, doc_id: str, root: Path) -> set[str]:
    return {Path(p).relative_to(root.resolve()).as_posix() for p in a.index.paths_for(doc_id)}


def test_shared_text_survives_until_every_copy_is_edited(tmp_path):  # (6)
    corpus = _corpus(tmp_path)
    _write(corpus / "a" / "policy.txt", OLD)
    _write(corpus / "b" / "policy.txt", OLD)
    a = _assistant(tmp_path / "idx")
    a.ingest(corpus, log=_quiet)
    old_id = next(iter({c.doc_id for c in a.index.chunks.values() if "30 days" in c.text}))
    assert _recorded(a, old_id, corpus) == {"a/policy.txt", "b/policy.txt"}
    _write(corpus / "a" / "policy.txt", NEW)
    a.ingest(corpus, log=_quiet)
    b = _assistant(tmp_path / "idx")
    assert _has(b, "30 days") == {"vector": True, "keyword": True}
    assert _recorded(b, old_id, corpus) == {"b/policy.txt"}
    _write(corpus / "b" / "policy.txt", NEW)
    b.ingest(corpus, log=_quiet)
    for c in (b, _assistant(tmp_path / "idx")):
        assert not any("30 days" in ch.text for ch in c.index.chunks.values())
        assert _recorded(c, old_id, corpus) == set()


def test_swapped_texts_both_stay(tmp_path):  # (7)
    corpus = _corpus(tmp_path)
    other = "Exchanges are accepted within 60 days of purchase."
    _write(corpus / "a" / "policy.txt", OLD)
    _write(corpus / "b" / "policy.txt", other)
    a = _assistant(tmp_path / "idx")
    a.ingest(corpus, log=_quiet)
    id_by_text = {c.text: c.doc_id for c in a.index.chunks.values()}
    _write(corpus / "a" / "policy.txt", other)
    _write(corpus / "b" / "policy.txt", OLD)
    a.ingest(corpus, log=_quiet)
    for b in (a, _assistant(tmp_path / "idx")):
        assert _has(b, "30 days") == {"vector": True, "keyword": True}
        assert _has(b, "60 days") == {"vector": True, "keyword": True}
        assert _recorded(b, id_by_text[other], corpus) == {"a/policy.txt"}
        assert _recorded(b, id_by_text[OLD], corpus) == {"b/policy.txt"}


def test_legacy_documents_are_never_removed(tmp_path):  # (8)
    corpus = _corpus(tmp_path)
    _write(corpus / "policy.txt", OLD)
    a = _assistant(tmp_path / "idx")
    a.ingest(corpus, log=_quiet)
    (tmp_path / "idx" / "sources.json").unlink()  # as an index built before T15 has no recorded paths
    a = _assistant(tmp_path / "idx")
    old_ids = _chunk_ids(a, "policy.txt", "30 days")
    assert a.ingest(corpus, log=_quiet)["skipped"] == 1 + len(FILLER)
    assert a.index.paths_for(next(iter(_doc_ids(a, "30 days")))) == set()
    _write(corpus / "policy.txt", NEW)
    a.ingest(corpus, log=_quiet)
    for b in (a, _assistant(tmp_path / "idx")):
        assert _chunk_ids(b, "policy.txt", "30 days") == old_ids
        assert _has(b, "30 days") == {"vector": True, "keyword": True}
        assert _has(b, "45 days") == {"vector": True, "keyword": True}


def test_sources_file_is_plain_json(tmp_path):
    corpus = _corpus(tmp_path)
    _write(corpus / "policy.txt", OLD)
    a = _assistant(tmp_path / "idx")
    a.ingest(corpus, log=_quiet)
    data = json.loads((tmp_path / "idx" / "sources.json").read_text())
    assert data[str((corpus / "policy.txt").resolve())] == next(iter(_doc_ids(a, "30 days")))
    assert len(data) == 1 + len(FILLER)


@pytest.mark.parametrize("bad", ["[]", "not json", '{"x": 1}'])
def test_corrupt_sources_file_is_refused(tmp_path, bad):
    (tmp_path / "idx").mkdir()
    _assistant(tmp_path / "idx")
    (tmp_path / "idx" / "sources.json").write_text(bad)
    with pytest.raises(RuntimeError, match="sources.json"):
        _assistant(tmp_path / "idx")
