"""T23: `eval --out` rows record hits; `python -m docqa triage` classifies each miss. No index, no model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import docqa.cli as cli  # noqa: E402
from docqa.chunking import Chunk  # noqa: E402
from docqa.evaluate import run_eval  # noqa: E402
from docqa.retrieve import Hit  # noqa: E402

ITEMS = [
    {"question": "q top", "doc": "refund", "page": 2},
    {"question": "q low", "doc": "lease", "page": 3},
    {"question": "q page", "doc": "handbook", "page": 5},
    {"question": "q doc", "doc": "Employee_Handbook_2026"},
    {"question": "q none", "answerable": False},
]
ROWS = [
    {"question": "q top", "rank": 1, "hits": [{"doc": "Refund_Policy.pdf", "page": 2}]},
    {"question": "q low", "rank": 2, "hits": [{"doc": "Lease.pdf", "page": 1}, {"doc": "Lease.pdf", "page": 3}]},
    {"question": "q page", "rank": None, "hits": [{"doc": "junk.pdf", "page": 1}, {"doc": "Handbook.docx", "page": 4}]},
    {"question": "q doc", "rank": None, "hits": [{"doc": "Employee_Handbook_2025.pdf", "page": 1}]},
    {"question": "q none", "rank": None, "hits": [{"doc": "Refund_Policy.pdf", "page": 1}]},
]
LINES = [
    "LOW_RANK    rank #2     expected lease p.3  q low",
    "WRONG_PAGE  rank miss   expected handbook p.5  q page",
    "WRONG_DOC   rank miss   expected Employee_Handbook_2026 any page  q doc",
]
COUNTS = ["FOUND_TOP: 1", "LOW_RANK: 1", "WRONG_PAGE: 1", "WRONG_DOC: 1", "SKIPPED: 1"]


@pytest.fixture(autouse=True)
def no_index(tmp_path, monkeypatch):
    """Every triage run must work without an index: point at a missing dir and forbid Assistant."""
    def no_assistant(*a, **k):
        raise AssertionError("triage must not construct Assistant")

    monkeypatch.setattr(cli, "Assistant", no_assistant)
    monkeypatch.setattr(cli, "get_settings", no_assistant)
    monkeypatch.setenv("DOCQA_INDEX_DIR", str(tmp_path / "no-such-index"))
    yield
    assert not (tmp_path / "no-such-index").exists()


def _files(tmp_path: Path, rows: list, items: list, raw: str | None = None) -> tuple[str, str]:
    res, ev = tmp_path / "results.json", tmp_path / "evalset.jsonl"
    res.write_text(raw if raw is not None else json.dumps({"summary": {}, "rows": rows}), encoding="utf-8")
    ev.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    return str(res), str(ev)


def _run(capsys, tmp_path, rows=ROWS, items=ITEMS, raw=None) -> tuple[int, str, str]:
    res, ev = _files(tmp_path, rows, items, raw)
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        cli.main(["triage", res, ev])
    out = capsys.readouterr()
    return e.value.code, out.out, out.err


def test_one_item_per_category_exact_report(capsys, tmp_path):
    code, out, _ = _run(capsys, tmp_path)
    assert code == 1
    assert out.splitlines() == LINES + COUNTS + ["UNMATCHED_ROWS: 0"]


def test_no_page_item_found_at_rank_4_is_low_rank(capsys, tmp_path):
    hits = [{"doc": "Handbook.pdf", "page": p} for p in (1, 2, 3, 9)]
    code, out, _ = _run(capsys, tmp_path, [{"question": "q", "rank": 4, "hits": hits}],
                        [{"question": "q", "doc": "handbook"}])
    assert code == 0
    assert out.splitlines()[0] == "LOW_RANK    rank #4     expected handbook any page  q"
    assert "WRONG_PAGE: 0" in out


def test_substring_runs_from_expected_name_into_hit_name(capsys, tmp_path):
    """`Employee_Handbook_2026` is not in `Employee_Handbook_2025.pdf`, even though they share a stem."""
    rows = [{"question": "q", "rank": None, "hits": [{"doc": "Employee_Handbook_2025.pdf", "page": 5}]}]
    code, out, _ = _run(capsys, tmp_path, rows, [{"question": "q", "doc": "Employee_Handbook_2026", "page": 5}])
    assert code == 1
    assert "WRONG_DOC: 1" in out and "WRONG_PAGE: 0" in out


def test_rank_wins_over_an_earlier_wrong_page_hit(capsys, tmp_path):
    rows = [{"question": "q", "rank": 2, "hits": [{"doc": "Lease.pdf", "page": 9}, {"doc": "Lease.pdf", "page": 3}]}]
    code, out, _ = _run(capsys, tmp_path, rows, [{"question": "q", "doc": "lease", "page": 3}])
    assert code == 0
    assert "LOW_RANK: 1" in out and "WRONG_PAGE: 0" in out


def test_unanswerable_with_hits_is_skipped_only(capsys, tmp_path):
    rows = [{"question": "u", "rank": None, "hits": [{"doc": "Refund.pdf", "page": 1}]}]
    code, out, _ = _run(capsys, tmp_path, rows, [{"question": "u", "answerable": False}])
    assert code == 0
    assert out.splitlines() == ["FOUND_TOP: 0", "LOW_RANK: 0", "WRONG_PAGE: 0", "WRONG_DOC: 0", "SKIPPED: 1",
                                "UNMATCHED_ROWS: 0"]


def test_extra_row_is_counted_and_changes_nothing_else(capsys, tmp_path):
    extra = ROWS + [{"question": "q gone", "rank": None, "hits": []}]
    code, out, _ = _run(capsys, tmp_path, extra)
    assert code == 1
    assert out.splitlines() == LINES + COUNTS + ["UNMATCHED_ROWS: 1"]


def test_all_found_or_low_rank_exits_0(capsys, tmp_path):
    code, out, _ = _run(capsys, tmp_path, ROWS[:2], ITEMS[:2])
    assert code == 0
    assert out.splitlines() == [LINES[0], "FOUND_TOP: 1", "LOW_RANK: 1", "WRONG_PAGE: 0", "WRONG_DOC: 0",
                                "SKIPPED: 0", "UNMATCHED_ROWS: 0"]


@pytest.mark.parametrize("case, rows, items, raw, message", [
    ("unreadable", None, ITEMS, "{not json", "cannot read results"),
    ("ablate file", None, ITEMS, json.dumps({"ablation": [{"mode": "hybrid"}]}), "--ablate"),
    ("no hits", [{"question": i["question"], "rank": None} for i in ITEMS], ITEMS, None, "re-run"),
    ("duplicate row", ROWS + [ROWS[0]], ITEMS, None, "duplicate question: q top"),
    ("duplicate item", ROWS, ITEMS + [ITEMS[1]], None, "duplicate question: q low"),
    ("item without row", ROWS[:4], ITEMS, None, "no results row: q none"),
])
def test_exit_2_cases(capsys, tmp_path, case, rows, items, raw, message):
    code, out, err = _run(capsys, tmp_path, rows, items, raw)
    assert code == 2, case
    assert out == ""
    assert message in err


def test_missing_and_broken_eval_file_exit_2(capsys, tmp_path):
    res, _ = _files(tmp_path, ROWS, ITEMS)
    for evalset, message in [(str(tmp_path / "nope.jsonl"), "cannot read eval set"), (res, "line 1")]:
        capsys.readouterr()
        with pytest.raises(SystemExit) as e:
            cli.main(["triage", res, evalset])
        assert e.value.code == 2
        assert message in capsys.readouterr().err


def _hit(name: str, page: int, i: int) -> Hit:
    return Hit(Chunk(f"c{i}", f"d{i}", name, page, f"text {i}", f"text {i}"), 1.0, i, i)


class StubAssistant:
    """Returns fixed hits per question; it is never given the item's expected doc or page."""

    def __init__(self, hits_by_question: dict[str, list[Hit]]):
        self.hits_by_question = hits_by_question

    def search(self, question, client=None, mode="hybrid"):
        return list(self.hits_by_question[question])


def test_run_eval_rows_carry_hits_for_every_item():
    stub = StubAssistant({
        "a": [_hit("junk.pdf", 7, 1), _hit("Refund.pdf", 2, 2)],
        "u": [_hit("Lease.pdf", 1, 3)],
        "z": [],
    })
    items = [{"question": "a", "doc": "refund", "page": 2}, {"question": "u", "answerable": False},
             {"question": "z", "doc": "refund"}]
    rows = run_eval(stub, items)["rows"]
    assert rows[0]["hits"] == [{"doc": "junk.pdf", "page": 7}, {"doc": "Refund.pdf", "page": 2}]
    assert rows[0]["rank"] == 2
    assert rows[1]["hits"] == [{"doc": "Lease.pdf", "page": 1}]
    assert rows[2]["hits"] == []


def test_run_eval_output_triages_end_to_end(capsys, tmp_path):
    """A real `run_eval` result, written as `eval --out` does, triages without edits."""
    stub = StubAssistant({"a": [_hit("Refund.pdf", 2, 1)], "b": [_hit("Refund.pdf", 9, 2)]})
    items = [{"question": "a", "doc": "refund", "page": 2}, {"question": "b", "doc": "refund", "page": 3}]
    raw = json.dumps(run_eval(stub, items))
    code, out, _ = _run(capsys, tmp_path, None, items, raw)
    assert code == 1
    assert out.splitlines()[0] == "WRONG_PAGE  rank miss   expected refund p.3  b"


@pytest.mark.parametrize("with_hits", [True, False])
def test_compare_reads_files_with_and_without_hits(capsys, tmp_path, with_hits):
    rows_b = [{"question": "q1", "rank": 1}, {"question": "q2", "rank": None}]
    rows_a = [{"question": "q1", "rank": None}, {"question": "q2", "rank": 2}]
    if with_hits:
        for r in rows_b + rows_a:
            r["hits"] = [{"doc": "Refund.pdf", "page": 1}]
    for name, rows in (("b.json", rows_b), ("a.json", rows_a)):
        (tmp_path / name).write_text(json.dumps({"summary": {"hit@k": 0.5, "mrr": 0.5}, "rows": rows}), encoding="utf-8")
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        cli.main(["compare", str(tmp_path / "b.json"), str(tmp_path / "a.json")])
    assert e.value.code == 1
    assert capsys.readouterr().out.splitlines()[:2] == ["broken     q1  (#1 -> miss)", "fixed      q2  (miss -> #2)"]
