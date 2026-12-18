"""T18: `python -m docqa compare before.json after.json` on hand-written result files. No index, no model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import docqa.cli as cli  # noqa: E402

QS = ["q1 refund window", "q2 payment terms", "q3 notice period", "q4 late fee", "q5 pet policy", "q6 Q2 revenue"]


@pytest.fixture(autouse=True)
def no_index(tmp_path, monkeypatch):
    """Every compare run must work without an index: point at a missing dir and forbid Assistant."""
    def no_assistant(*a, **k):
        raise AssertionError("compare must not construct Assistant")

    monkeypatch.setattr(cli, "Assistant", no_assistant)
    monkeypatch.setenv("DOCQA_INDEX_DIR", str(tmp_path / "no-such-index"))
    yield
    assert not (tmp_path / "no-such-index").exists()


def _write(path: Path, ranks: list, summary: dict) -> str:
    rows = [{"question": q, "rank": r} for q, r in zip(QS, ranks)]
    path.write_text(json.dumps({"summary": summary, "rows": rows}), encoding="utf-8")
    return str(path)


def _run(capsys, *args) -> tuple[int, str, str]:
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        cli.main(["compare", *args])
    out = capsys.readouterr()
    return e.value.code, out.out, out.err


def _line(out: str, question: str) -> str:
    return next(l for l in out.splitlines() if question in l)


@pytest.fixture
def pair(tmp_path):
    # five answerable questions (q5 missed in both) plus one unanswerable (q6, rank null in both)
    before = _write(tmp_path / "before.json", [1, 3, None, 2, None, None], {"questions": 6, "hit@k": 0.6, "mrr": 0.367})
    after = _write(tmp_path / "after.json", [1, 1, 2, 2, None, None], {"questions": 6, "hit@k": 0.8, "mrr": 0.6})
    return before, after


def test_compare_exact_deltas_from_summary(pair, capsys):
    code, out, _ = _run(capsys, *pair)
    assert code == 0
    assert "hit@k +0.200" in out and "mrr +0.233" in out
    assert _line(out, "q2").startswith("moved") and "#3 -> #1" in _line(out, "q2")
    assert _line(out, "q3").startswith("fixed")
    for q in ("q1", "q4", "q5", "q6"):
        assert _line(out, q).startswith("unchanged")


def test_compare_reverse_order_is_broken(pair, capsys):
    code, out, _ = _run(capsys, pair[1], pair[0])
    assert code == 1
    assert "hit@k -0.200" in out and "mrr -0.233" in out
    assert _line(out, "q3").startswith("broken") and "#2 -> miss" in _line(out, "q3")


def test_compare_fixed_and_broken_with_equal_hit_rate_exits_1(tmp_path, capsys):
    s = {"questions": 6, "hit@k": 0.6, "mrr": 0.5}
    before = _write(tmp_path / "b.json", [1, None, 1, 1, None, None], s)
    after = _write(tmp_path / "a.json", [None, 1, 1, 1, None, None], s)
    code, out, _ = _run(capsys, before, after)
    assert code == 1
    assert _line(out, "q1").startswith("broken") and _line(out, "q2").startswith("fixed")
    assert "hit@k +0.000" in out


def test_compare_moved_only_exits_0(tmp_path, capsys):
    s = {"questions": 6, "hit@k": 0.6, "mrr": 0.5}
    before = _write(tmp_path / "b.json", [3, None, 1, 1, None, None], s)
    after = _write(tmp_path / "a.json", [1, None, 1, 1, None, None], s)
    code, out, _ = _run(capsys, before, after)
    assert code == 0
    assert _line(out, "q1").startswith("moved") and "#3 -> #1" in _line(out, "q1")


def test_compare_identical_files_all_unchanged(pair, capsys):
    code, out, _ = _run(capsys, pair[0], pair[0])
    assert code == 0
    assert all(_line(out, q).startswith("unchanged") for q in QS)
    assert "hit@k +0.000" in out and "mrr +0.000" in out


def test_compare_null_metric_prints_na(tmp_path, capsys):
    before = _write(tmp_path / "b.json", [None] * 6, {"questions": 6, "hit@k": None, "mrr": None})
    code, out, _ = _run(capsys, before, before)
    assert code == 0 and "hit@k n/a" in out and "mrr n/a" in out


def _rows_file(path: Path, rows: list) -> str:
    path.write_text(json.dumps({"summary": {"hit@k": 1.0, "mrr": 1.0}, "rows": rows}), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("kind", ["duplicate", "only_in_one", "ablate", "invalid_json", "missing_file"])
def test_compare_unusable_files_exit_2(pair, tmp_path, capsys, kind):
    bad = tmp_path / "bad.json"
    if kind == "duplicate":
        _rows_file(bad, [{"question": q, "rank": 1} for q in QS] + [{"question": QS[0], "rank": 2}])
    elif kind == "only_in_one":
        _rows_file(bad, [{"question": q, "rank": 1} for q in QS[:-1]] + [{"question": "q7 new question", "rank": 1}])
    elif kind == "ablate":
        bad.write_text(json.dumps({"ablation": [{"mode": "hybrid", "hit@k": 0.9, "mrr": 0.8}]}), encoding="utf-8")
    elif kind == "invalid_json":
        bad.write_text('{"summary": {', encoding="utf-8")
    code, out, err = _run(capsys, pair[0], str(bad))
    assert code == 2 and out == "" and "error:" in err
    if kind == "duplicate":
        assert QS[0] in err
    if kind == "only_in_one":
        assert "q7 new question" in err and QS[-1] in err


def test_compare_delta_never_prints_negative_zero():
    from docqa.compare import delta

    assert delta({"mrr": 0.5}, {"mrr": 0.4999}, "mrr") == "+0.000"
    assert delta({"mrr": 0.5}, {"mrr": None}, "mrr") == "n/a"
