"""T24: scripts/chunk_sweep.py, one fresh index per chunk_words:overlap_words pair. Hash embedder only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import chunk_sweep as cs  # noqa: E402
from docqa.config import Settings  # noqa: E402
from docqa.evaluate import load_evalset, run_eval  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402

CORPUS, EVALSET = ROOT / "evals/fixture_corpus", ROOT / "evals/sample.jsonl"
GRID = "120:20,220:40,400:60"


def _run(capsys, *args) -> tuple[int, str, str]:
    capsys.readouterr()
    code = cs.main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def _table_rows(out: str) -> list[list[str]]:
    return [[c.strip() for c in line.strip("|").split("|")] for line in out.splitlines()[2:]]


@pytest.fixture(scope="module")
def fixture_sweep(tmp_path_factory):
    """The script's printed rows and --out rows for GRID on the fixture corpus, run once."""
    out_file = tmp_path_factory.mktemp("sweep") / "sweep.json"
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cs.main(["--corpus", str(CORPUS), "--evalset", str(EVALSET), "--grid", GRID, "--out", str(out_file)])
    assert code == 0
    return _table_rows(buf.getvalue()), json.loads(out_file.read_text(encoding="utf-8"))


def _independent(tmp_path, chunk: int, overlap: int) -> tuple[int, dict]:
    a = Assistant(Settings(index_dir=tmp_path / f"idx{chunk}", chunk_words=chunk, overlap_words=overlap,
                           embedder="hash", rerank=False))
    a.ingest(CORPUS, log=lambda *_: None)
    return len(a.index.chunks), run_eval(a, load_evalset(EVALSET))["summary"]


def test_default_pair_matches_the_stored_baseline(fixture_sweep):
    printed, rows = fixture_sweep
    base = json.loads((ROOT / "evals/baseline.json").read_text())
    row = next(r for r in rows if (r["chunk_words"], r["overlap_words"]) == (220, 40))
    assert round(row["hit@k"], 3) == base["hit@k"] and round(row["mrr"], 3) == base["mrr"]
    line = next(p for p in printed if p[:2] == ["220", "40"])
    assert line[3:5] == [f"{base['hit@k']:.3f}", f"{base['mrr']:.3f}"]


def test_every_row_equals_an_independent_run(fixture_sweep, tmp_path):
    printed, rows = fixture_sweep
    assert [(r["chunk_words"], r["overlap_words"]) for r in rows] == [(120, 20), (220, 40), (400, 60)]
    assert len(printed) == len(rows)
    for line, row in zip(printed, rows):
        chunks, summary = _independent(tmp_path, row["chunk_words"], row["overlap_words"])
        assert row["chunks"] == chunks and line[2] == str(chunks)
        for i, m in enumerate(cs.METRICS):
            assert round(row[m], 3) == round(summary[m], 3), m
            assert line[3 + i] == f"{summary[m]:.3f}", m


def test_chunks_increase_as_chunk_words_falls(fixture_sweep):
    _, rows = fixture_sweep
    by_size = {r["chunk_words"]: r["chunks"] for r in rows}
    assert by_size[400] < by_size[220] < by_size[120]


def _one_page_corpus(tmp_path: Path) -> Path:
    """One page of 30 paragraphs x 20 words (600 words, under the .txt pseudo-page size)."""
    folder = tmp_path / "corpus"
    folder.mkdir()
    paras = [" ".join(f"a{(p + i) % 10}" for i in range(20)) for p in range(30)]
    (folder / "page.txt").write_text("\n\n".join(paras), encoding="utf-8")
    return folder


def test_overlap_is_honored(capsys, tmp_path):
    corpus = _one_page_corpus(tmp_path)
    code, out, _ = _run(capsys, "--corpus", str(corpus), "--evalset", str(EVALSET), "--grid", "220:10,220:40,220:100")
    assert code == 0
    counts = [int(r[2]) for r in _table_rows(out)]
    assert len(set(counts)) == 3, counts
    assert counts == [3, 4, 5]  # today's chunker


def test_same_grid_twice_prints_identical_rows(capsys, tmp_path):
    corpus = _one_page_corpus(tmp_path)
    args = ("--corpus", str(corpus), "--evalset", str(EVALSET), "--grid", "120:20,220:40")
    first, second = _run(capsys, *args), _run(capsys, *args)
    assert first == second and first[0] == 0


def test_out_writes_one_object_per_pair_in_grid_order(capsys, tmp_path):
    corpus, out_file = _one_page_corpus(tmp_path), tmp_path / "o.json"
    _run(capsys, "--corpus", str(corpus), "--evalset", str(EVALSET), "--grid", "400:60,120:20,220:40",
         "--out", str(out_file))
    rows = json.loads(out_file.read_text(encoding="utf-8"))
    assert [(r["chunk_words"], r["overlap_words"]) for r in rows] == [(400, 60), (120, 20), (220, 40)]
    assert all(set(r) == {"chunk_words", "overlap_words", "chunks", *cs.METRICS} for r in rows)


@pytest.fixture
def no_build(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no index may be built")

    monkeypatch.setattr(cs, "Assistant", boom)


@pytest.mark.parametrize("grid, message", [
    ("", "empty"),
    (" , ", "empty"),
    ("220", "two integers"),
    ("220:40:1", "two integers"),
    ("a:40", "two integers"),
    ("220:4.5", "two integers"),
    ("220:220", "smaller"),
    ("100:150", "smaller"),
    ("0:0", "positive"),
    ("220:0", "positive"),
    ("-5:2", "positive"),
    ("220:40,220:40", "twice"),
    ("120:20,220:220,400:60", "smaller"),  # a bad pair mid-grid stops the run before the first pair is built
])
def test_bad_grid_exits_2_and_builds_nothing(capsys, no_build, grid, message):
    code, out, err = _run(capsys, "--corpus", str(CORPUS), "--evalset", str(EVALSET), f"--grid={grid}")
    assert code == 2 and out == ""
    assert message in err


def test_missing_inputs_exit_2_and_build_nothing(capsys, no_build, tmp_path):
    for corpus, evalset, message in [(tmp_path / "nope", EVALSET, "corpus"), (CORPUS, tmp_path / "nope.jsonl", "eval set")]:
        code, out, err = _run(capsys, "--corpus", str(corpus), "--evalset", str(evalset), "--grid", "220:40")
        assert code == 2 and out == ""
        assert message in err


def test_missing_out_folder_exits_2_before_building(capsys, no_build, tmp_path):
    code, out, err = _run(capsys, "--corpus", str(CORPUS), "--evalset", str(EVALSET), "--grid", "220:40",
                          "--out", str(tmp_path / "no-dir" / "o.json"))
    assert code == 2 and out == "" and "--out folder" in err


def test_query_rewriting_stays_off(capsys, tmp_path, monkeypatch):
    """DOCQA_REWRITE=1 in the environment must not make the sweep call a model."""
    monkeypatch.setenv("DOCQA_REWRITE", "1")
    code, _, _ = _run(capsys, "--corpus", str(_one_page_corpus(tmp_path)), "--evalset", str(EVALSET), "--grid", "220:40")
    assert code == 0


def test_never_touches_data_index(capsys, tmp_path, monkeypatch):
    index = ROOT / "data" / "index"
    before = sorted((p.name, p.stat().st_mtime_ns) for p in index.rglob("*")) if index.exists() else None
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DOCQA_INDEX_DIR", raising=False)
    code, _, _ = _run(capsys, "--corpus", str(_one_page_corpus(tmp_path)), "--evalset", str(EVALSET), "--grid", "220:40")
    assert code == 0
    assert not (tmp_path / "data").exists()
    after = sorted((p.name, p.stat().st_mtime_ns) for p in index.rglob("*")) if index.exists() else None
    assert before == after
