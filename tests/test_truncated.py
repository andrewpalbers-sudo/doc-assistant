"""T27: an answer cut off at max_tokens is flagged, and nothing else changes."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from docqa.answer import NOT_FOUND, answer
from docqa.chunking import Chunk
from docqa.cli import TRUNCATED_NOTE
from docqa.retrieve import Hit

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).parent / "golden_t27"  # recorded from main before T27, same fake client
_MISSING = object()


class StopClient:
    """Fake client whose reply carries a `stop_reason` (or none, when given _MISSING)."""

    def __init__(self, reply: str, stop_reason=_MISSING):
        extra = {} if stop_reason is _MISSING else {"stop_reason": stop_reason}
        self.calls = 0

        def create(**kw):
            self.calls += 1
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)], **extra)

        self.messages = SimpleNamespace(create=create)


def _hits() -> list[Hit]:
    text = "The late fee is 50 dollars."
    chunk = Chunk("c1", "d1", "fees.txt", 2, text, "Document: fees.txt\n" + text)
    return [Hit(chunk, 1.0, 1, 1)]


def _answer(reply: str, stop_reason=_MISSING):
    return answer("late fee?", _hits(), "m", client=StopClient(reply, stop_reason))


def test_max_tokens_is_truncated():
    assert _answer("The late fee is 50 dollars [1] and", "max_tokens").truncated is True


@pytest.mark.parametrize("stop_reason", [_MISSING, None, "end_turn", "stop_sequence", "MAX_TOKENS"])
def test_other_stop_reasons_are_not_truncated(stop_reason):
    assert _answer("The late fee is 50 dollars [1].", stop_reason).truncated is False


def test_no_hits_is_not_truncated_and_skips_the_client():
    client = StopClient("x", "max_tokens")
    ans = answer("late fee?", [], "m", client=client)
    assert ans.text == NOT_FOUND and ans.truncated is False and client.calls == 0


def test_truncated_answer_keeps_citations_and_grounded():
    text = "The late fee is 50 dollars [1] and also"
    cut, whole = _answer(text, "max_tokens"), _answer(text, "end_turn")
    assert [c.n for c in cut.citations] == [1] and cut.citations == whole.citations
    assert cut.grounded == whole.grounded is True
    bad = "See [7] for"
    assert _answer(bad, "max_tokens").grounded == _answer(bad).grounded is False


# --- CLI output against main's, recorded with the same fake client --------------

@pytest.fixture
def cli_index(tmp_path, monkeypatch):
    from docqa.cli import main

    monkeypatch.setenv("DOCQA_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("DOCQA_EMBEDDER", "hash")
    monkeypatch.setenv("DOCQA_RERANK", "0")
    main(["ingest", str(ROOT / "evals/fixture_corpus")])
    return tmp_path


def _run(capsys, monkeypatch, argv, client) -> str:
    from docqa.cli import main

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda: client))
    capsys.readouterr()
    main(argv)
    return capsys.readouterr().out


ASK = ["ask", "What is the late fee?"]
ASK_REPLY = "The late fee is due after day 5 [1]. See [2]."


@pytest.mark.parametrize("stop_reason", [_MISSING, "end_turn"])
def test_ask_output_unchanged_when_not_truncated(cli_index, capsys, monkeypatch, stop_reason):
    out = _run(capsys, monkeypatch, ASK, StopClient(ASK_REPLY, stop_reason))
    assert out == (GOLDEN / "ask.txt").read_text(encoding="utf-8")


def test_ask_prints_note_once_when_truncated(cli_index, capsys, monkeypatch):
    out = _run(capsys, monkeypatch, ASK, StopClient(ASK_REPLY, "max_tokens"))
    assert out == (GOLDEN / "ask.txt").read_text(encoding="utf-8") + TRUNCATED_NOTE + "\n"
    assert out.count(TRUNCATED_NOTE) == 1
    assert TRUNCATED_NOTE == "(cut off at the token limit; the answer may be incomplete)"


@pytest.mark.parametrize("stop_reason", [_MISSING, "max_tokens"])
def test_eval_answers_output_unchanged(cli_index, capsys, monkeypatch, tmp_path, stop_reason):
    out_file = tmp_path / "out.json"
    argv = ["eval", str(ROOT / "evals/sample.jsonl"), "--answers", "--out", str(out_file)]
    out = _run(capsys, monkeypatch, argv, StopClient("Per policy [1].", stop_reason))
    assert out == (GOLDEN / "eval_stdout.txt").read_text(encoding="utf-8")
    assert out_file.read_bytes() == (GOLDEN / "out.json").read_bytes()
