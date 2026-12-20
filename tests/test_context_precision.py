"""T19: context precision, the share of returned hits that are a right passage. No LLM, hash embedder only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa.chunking import Chunk  # noqa: E402
from docqa.config import Settings  # noqa: E402
from docqa.evaluate import _is_match, ablation_table, load_evalset, run_ablation, run_eval  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402
from docqa.retrieve import Hit  # noqa: E402

# hit@k, MRR and ablation tables recorded on main before T19, on the fixture corpus with the hash embedder.
MAIN_SCORES = {"hard": (0.812, 0.661), "sample": (0.938, 0.815)}
MAIN_ABLATION = {
    "hard": "| retrieval | hit@6 | MRR |\n|---|---|---|\n| vector only | 0.750 | 0.497 |\n"
            "| keyword only (BM25) | 0.812 | 0.708 |\n| hybrid (RRF) | 0.812 | 0.661 |",
    "sample": "| retrieval | hit@6 | MRR |\n|---|---|---|\n| vector only | 0.812 | 0.677 |\n"
              "| keyword only (BM25) | 0.938 | 0.896 |\n| hybrid (RRF) | 0.938 | 0.815 |",
}
# `python -m docqa compare` output on main for the two old-format files written in the test below.
MAIN_COMPARE = ("broken     q1  (#1 -> miss)\nfixed      q2  (miss -> #2)\nunchanged  q3\n"
                "1 fixed, 1 broken, 0 moved, 1 unchanged\nhit@k +0.000\nmrr -0.250\n")


def _hit(name: str, page: int, i: int) -> Hit:
    return Hit(Chunk(f"c{i}", f"d{i}", name, page, f"text {i}", f"text {i}"), 1.0, i, i)


class StubAssistant:
    """Returns fixed hits per question; it is never given the item's expected doc or page."""

    def __init__(self, hits_by_question: dict[str, list[Hit]]):
        self.hits_by_question = hits_by_question

    def search(self, question, client=None, mode="hybrid"):
        return list(self.hits_by_question[question])


def _junk(n: int, start: int = 100) -> list[Hit]:
    return [_hit(f"junk_{i}.pdf", 1, i) for i in range(start, start + n)]


def test_two_of_six_hits_match():
    hits = [_hit("Refund_Policy.pdf", 4, 1), *_junk(2), _hit("refund_policy.pdf", 4, 2), *_junk(2, 200)]
    res = run_eval(StubAssistant({"q": hits}), [{"question": "q", "doc": "refund", "page": 4}])
    assert res["rows"][0]["precision"] == pytest.approx(2 / 6)
    assert res["summary"]["context_precision"] == 0.333


def test_wrong_page_counts_only_when_item_has_a_page():
    hits = [_hit("refund.pdf", 3, 1), _hit("refund.pdf", 4, 2)]
    stub = StubAssistant({"q": hits})
    with_page = run_eval(stub, [{"question": "q", "doc": "refund", "page": 4}])
    no_page = run_eval(stub, [{"question": "q", "doc": "refund"}])
    assert with_page["rows"][0]["precision"] == 0.5
    assert no_page["rows"][0]["precision"] == 1.0


def test_zero_hits_is_zero_and_lowers_the_mean():
    stub = StubAssistant({"a": [_hit("refund.pdf", 1, 1), *_junk(1)], "b": []})
    res = run_eval(stub, [{"question": "a", "doc": "refund"}, {"question": "b", "doc": "refund"}])
    assert [r["precision"] for r in res["rows"]] == [0.5, 0.0]
    assert res["summary"]["context_precision"] == 0.25


def test_unanswerable_items_are_left_out():
    stub = StubAssistant({"a": [_hit("refund.pdf", 1, 1), *_junk(1)], "u": _junk(6)})
    items = [{"question": "a", "doc": "refund"}, {"question": "u", "answerable": False}]
    res = run_eval(stub, items)
    assert res["rows"][1]["precision"] is None
    assert res["summary"]["context_precision"] == 0.5
    only_unanswerable = run_eval(stub, [{"question": "u", "answerable": False}])
    assert only_unanswerable["summary"]["context_precision"] is None
    assert only_unanswerable["summary"]["hit@k"] is None


def test_precision_differs_from_hit_at_k():
    hits = [_hit("refund.pdf", 2, 1), *_junk(5)]
    res = run_eval(StubAssistant({"q": hits}), [{"question": "q", "doc": "refund", "page": 2}])
    assert res["summary"]["hit@k"] == 1.0 and res["summary"]["mrr"] == 1.0
    assert res["summary"]["context_precision"] == 0.167


@pytest.fixture(scope="module")
def fixture_assistant(tmp_path_factory):
    a = Assistant(Settings(index_dir=tmp_path_factory.mktemp("cp_idx"), embedder="hash", rerank=False))
    assert a.ingest(ROOT / "evals/fixture_corpus", log=lambda *_: None)["failed"] == 0
    return a


@pytest.mark.parametrize("name", ["hard", "sample"])
def test_fixture_scores_unchanged_and_precision_recomputed(fixture_assistant, name):
    items = load_evalset(ROOT / f"evals/{name}.jsonl")
    summary = run_eval(fixture_assistant, items)["summary"]
    assert (summary["hit@k"], summary["mrr"]) == MAIN_SCORES[name]
    shares = []
    for item in items:
        if not item.get("answerable", True):
            continue
        hits = fixture_assistant.search(item["question"])
        shares.append(sum(1 for h in hits if _is_match(h, item)) / len(hits) if hits else 0.0)
    assert summary["context_precision"] == round(sum(shares) / len(shares), 3)
    assert 0.0 < summary["context_precision"] < summary["hit@k"]


@pytest.mark.parametrize("name", ["hard", "sample"])
def test_ablation_rows_gain_the_key_and_table_is_unchanged(fixture_assistant, name):
    rows = run_ablation(fixture_assistant, load_evalset(ROOT / f"evals/{name}.jsonl"))
    assert all(isinstance(r["context_precision"], float) for r in rows)
    assert ablation_table(rows, 6) == MAIN_ABLATION[name]


def test_compare_reads_old_format_files_as_main_did(tmp_path, capsys):
    from docqa.cli import main

    before = {"summary": {"questions": 3, "hit@k": 0.5, "mrr": 0.5},
              "rows": [{"question": "q1", "rank": 1}, {"question": "q2", "rank": None}, {"question": "q3", "rank": None}]}
    after = {"summary": {"questions": 3, "hit@k": 0.5, "mrr": 0.25},
             "rows": [{"question": "q1", "rank": None}, {"question": "q2", "rank": 2}, {"question": "q3", "rank": None}]}
    (tmp_path / "b.json").write_text(json.dumps(before), encoding="utf-8")
    (tmp_path / "a.json").write_text(json.dumps(after), encoding="utf-8")
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(["compare", str(tmp_path / "b.json"), str(tmp_path / "a.json")])
    assert exc.value.code == 1
    assert capsys.readouterr().out == MAIN_COMPARE
