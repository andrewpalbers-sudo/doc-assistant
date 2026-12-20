"""T21: `ingest <folder> --prune` removes the chunks of files deleted from that folder, and nothing else."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa import cli, pipeline  # noqa: E402
from docqa.config import Settings  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402

GONE = "Zebra crossings near the garage are repainted every April by the city."
FILLER = [
    "The office is closed on public holidays.",
    "Parking permits are renewed every January.",
    "Printer toner is stored in the supply room.",
    "Visitors sign in at the front desk.",
]
MAIN_STATS_KEYS = ["files", "skipped", "failed", "pages", "chunks"]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A temp index dir for the CLI, and a corpus with unrelated filler so BM25 weights the test terms."""
    idx = tmp_path / "idx"
    monkeypatch.setenv("DOCQA_INDEX_DIR", str(idx))
    monkeypatch.setenv("DOCQA_EMBEDDER", "hash")
    monkeypatch.setenv("DOCQA_RERANK", "0")
    monkeypatch.setenv("DOCQA_REWRITE", "0")
    corpus = tmp_path / "docs"
    for i, text in enumerate(FILLER):
        _write(corpus / "filler" / f"note{i}.txt", text)
    return idx, corpus


def _ingest(capsys, folder: Path, *flags: str) -> dict:
    capsys.readouterr()
    cli.main(["ingest", str(folder), *flags])
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _open(idx: Path) -> Assistant:
    return Assistant(Settings(index_dir=idx, embedder="hash", rerank=False))


def _names(a: Assistant) -> set[str]:
    return {c.doc_name for c in a.index.chunks.values()}


def _sources(idx: Path) -> dict[str, str]:
    return json.loads((idx / "sources.json").read_text(encoding="utf-8"))


def _seen_anywhere(a: Assistant, idx: Path, name: str, phrase: str, capsys) -> dict[str, bool]:
    hits = a.search(phrase, 6)
    kw = a.index.keyword_search(phrase, 6)
    capsys.readouterr()
    cli.main(["docs"])
    docs = capsys.readouterr().out
    return {
        "search": any(h.chunk.doc_name == name for h in hits),
        "keyword": any(a.index.chunks[cid].doc_name == name for cid, _ in kw),
        "docs": name in docs,
        "sources": any(Path(p).name == name for p in _sources(idx)),
    }


def test_prune_removes_deleted_file_everywhere(env, capsys):  # (1)
    idx, corpus = env
    gone = _write(corpus / "a.txt", GONE)
    _ingest(capsys, corpus)
    assert all(_seen_anywhere(_open(idx), idx, "a.txt", "zebra crossings repainted", capsys).values())
    gone.unlink()
    stats = _ingest(capsys, corpus, "--prune")
    assert stats["pruned"] == 1
    for a in (_open(idx), _open(idx)):  # reopened from disk each time
        assert not any(_seen_anywhere(a, idx, "a.txt", "zebra crossings repainted", capsys).values())
        assert "a.txt" not in _names(a)


def test_without_prune_nothing_changes(env, capsys):  # (2)
    idx, corpus = env
    gone = _write(corpus / "a.txt", GONE)
    _ingest(capsys, corpus)
    gone.unlink()
    before = (idx / "chunks.jsonl").read_bytes(), (idx / "sources.json").read_bytes()
    stats = _ingest(capsys, corpus)
    assert list(stats) == MAIN_STATS_KEYS
    assert ((idx / "chunks.jsonl").read_bytes(), (idx / "sources.json").read_bytes()) == before
    assert "a.txt" in _names(_open(idx))
    assert _ingest(capsys, corpus, "--prune")["pruned"] == 1  # the same state, pruned, does drop it
    assert "a.txt" not in _names(_open(idx))


def test_shared_text_kept_until_last_copy_is_pruned(env, capsys):  # (3)
    idx, corpus = env
    ax = _write(corpus / "a" / "x.txt", GONE)
    bx = _write(corpus / "b" / "x.txt", GONE)
    _ingest(capsys, corpus)
    doc_ids = {c.doc_id for c in _open(idx).index.chunks.values() if c.doc_name == "x.txt"}
    assert len(doc_ids) == 1
    ax.unlink()
    assert _ingest(capsys, corpus / "a", "--prune")["pruned"] == 0
    a = _open(idx)
    assert set(_sources(idx).values()) >= doc_ids and str(ax.resolve()) not in _sources(idx)
    assert str(bx.resolve()) in _sources(idx) and "x.txt" in _names(a)
    bx.unlink()
    assert _ingest(capsys, corpus / "b", "--prune")["pruned"] >= 1
    assert "x.txt" not in _names(_open(idx)) and not any(Path(p).name == "x.txt" for p in _sources(idx))


def test_prune_never_touches_other_folders(env, capsys):  # (4)
    idx, corpus = env
    _write(corpus / "a" / "keep.txt", "Alpha folder keeps this note about boilers.")
    by = _write(corpus / "b" / "y.txt", GONE)
    # a sibling whose name starts with "a" must not count as under folder "a"
    a2 = _write(corpus / "a2" / "z.txt", "Sibling folder note about elevators.")
    _ingest(capsys, corpus)
    by.unlink()
    a2.unlink()
    assert _ingest(capsys, corpus / "a", "--prune")["pruned"] == 0
    assert {"y.txt", "z.txt"} <= _names(_open(idx))
    assert {str(by.resolve()), str(a2.resolve())} <= set(_sources(idx))


def test_moved_and_renamed_files(env, capsys):  # (5)
    idx, corpus = env
    x = _write(corpus / "a" / "x.txt", GONE)
    r = _write(corpus / "a" / "old.txt", "Laundry room hours are 7 am to 10 pm daily.")
    _ingest(capsys, corpus)
    x_ids = {cid for cid, c in _open(idx).index.chunks.items() if c.doc_name == "x.txt"}
    old_chunks = sum(c.doc_name == "old.txt" for c in _open(idx).index.chunks.values())
    moved = corpus / "a" / "sub" / "x.txt"
    moved.parent.mkdir()
    shutil.move(x, moved)
    renamed = corpus / "a" / "new.txt"
    shutil.move(r, renamed)
    stats = _ingest(capsys, corpus / "a", "--prune")
    # the moved file is skipped as already indexed and never removed; only the renamed file's old chunks go
    assert stats["pruned"] == old_chunks and stats["skipped"] == 1 and stats["files"] == 1
    a = _open(idx)
    assert {cid for cid, c in a.index.chunks.items() if c.doc_name == "x.txt"} == x_ids
    src = _sources(idx)
    assert [p for p in src if Path(p).name == "x.txt"] == [str(moved.resolve())]
    assert "old.txt" not in _names(a) and "new.txt" in _names(a)
    assert [p for p in src if Path(p).name in ("old.txt", "new.txt")] == [str(renamed.resolve())]


def test_file_that_fails_to_load_keeps_its_chunks(env, capsys, monkeypatch):  # (6)
    idx, corpus = env
    bad = _write(corpus / "a.txt", GONE)
    _ingest(capsys, corpus)
    real = pipeline.load_file

    def flaky(path):
        if Path(path).name == "a.txt":
            raise OSError("locked")
        return real(path)

    monkeypatch.setattr(pipeline, "load_file", flaky)
    stats = _ingest(capsys, corpus, "--prune")
    assert stats["failed"] == 1 and stats["pruned"] == 0
    assert "a.txt" in _names(_open(idx)) and str(bad.resolve()) in _sources(idx)


@pytest.mark.parametrize("target, extra", [("missing", []), ("file", []), ("folder", ["--reset"])])
def test_bad_prune_calls_exit_2_and_change_nothing(env, capsys, target, extra):  # (7)
    idx, corpus = env
    _write(corpus / "a.txt", GONE)
    _ingest(capsys, corpus)
    before = (idx / "chunks.jsonl").read_bytes(), (idx / "sources.json").read_bytes()
    path = {"missing": corpus / "nope", "file": corpus / "a.txt", "folder": corpus}[target]
    with pytest.raises(SystemExit) as e:
        cli.main(["ingest", str(path), "--prune", *extra])
    assert e.value.code == 2
    assert ((idx / "chunks.jsonl").read_bytes(), (idx / "sources.json").read_bytes()) == before


def test_legacy_documents_are_never_pruned(env, capsys):  # (8)
    idx, corpus = env
    old = _write(corpus / "a.txt", GONE)
    _ingest(capsys, corpus)
    src = _sources(idx)
    legacy = {k: v for k, v in src.items() if Path(k).name != "a.txt"}
    (idx / "sources.json").write_text(json.dumps(legacy), encoding="utf-8")  # as if indexed before T15
    old.unlink()
    assert _ingest(capsys, corpus, "--prune")["pruned"] == 0
    assert "a.txt" in _names(_open(idx))


def test_pruning_the_only_file_leaves_a_valid_empty_index(tmp_path, monkeypatch, capsys):  # (9)
    idx = tmp_path / "idx"
    monkeypatch.setenv("DOCQA_INDEX_DIR", str(idx))
    monkeypatch.setenv("DOCQA_EMBEDDER", "hash")
    monkeypatch.setenv("DOCQA_RERANK", "0")
    only = _write(tmp_path / "docs" / "a.txt", GONE)
    _ingest(capsys, only.parent)
    only.unlink()
    assert _ingest(capsys, only.parent, "--prune")["pruned"] >= 1
    a = _open(idx)
    assert a.index.chunks == {} and a.index.sources == {} and a.search("zebra", 3) == []
    capsys.readouterr()
    cli.main(["docs"])
    assert capsys.readouterr().out.strip() == "0 chunks total"
