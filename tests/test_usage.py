"""T28: `eval --answers --usage` totals answer-call tokens. Offline: hash embedder, fake LLM."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa.answer import Answer, answer, read_usage  # noqa: E402
from docqa.chunking import Chunk  # noqa: E402
from docqa.judge import JUDGE_SYSTEM  # noqa: E402
from docqa.retrieve import Hit  # noqa: E402

NO_USAGE = object()  # a reply with no `usage` attribute at all


def _reply(text: str, usage) -> NS:
    msg = NS(content=[NS(type="text", text=text)])
    if usage is not NO_USAGE:
        msg.usage = usage
    return msg


class UsageClient:
    """Answer calls get the given usages in order; judge calls report huge usage and a verdict."""

    def __init__(self, usages: list):
        self.usages, self.calls = list(usages), {"answer": 0, "judge": 0}
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        if kw["system"] == JUDGE_SYSTEM:
            self.calls["judge"] += 1
            return _reply("VERDICT: SUPPORTED", NS(input_tokens=99999, output_tokens=99999))
        self.calls["answer"] += 1
        return _reply("Returns are accepted within 45 days [1].", self.usages.pop(0))


def _u(i, o) -> NS:
    return NS(input_tokens=i, output_tokens=o)


def _hit() -> list[Hit]:
    return [Hit(Chunk("c1", "d1", "doc1.pdf", 1, "Returns within 45 days.", "Returns within 45 days."), 1.0, 1, 1)]


# --- answer() reads usage ------------------------------------------------------


def test_answer_defaults_have_no_usage():
    a = Answer("q", "t")
    assert (a.input_tokens, a.output_tokens) == (None, None)


def test_answer_reads_valid_usage():
    a = answer("q?", _hit(), "fake", client=UsageClient([_u(120, 30)]))
    assert (a.input_tokens, a.output_tokens) == (120, 30)


@pytest.mark.parametrize("usage", [
    NO_USAGE, None, _u(True, 5), _u(5, False), _u(-5, 10), _u(10, -1), _u(1.5, 2),
    NS(input_tokens=10), NS(output_tokens=10), _u(None, 10), _u("10", 10),
])
def test_invalid_or_partial_usage_is_unreported(usage):
    msg = _reply("x", usage)
    assert read_usage(msg) == (None, None)
    a = answer("q?", _hit(), "fake", client=NS(messages=NS(create=lambda **kw: msg)))
    assert (a.input_tokens, a.output_tokens) == (None, None)


def test_zero_tokens_count():
    assert read_usage(_reply("x", _u(0, 0))) == (0, 0)


def test_no_hits_makes_no_call():
    client = UsageClient([])
    a = answer("q?", [], "fake", client=client)
    assert client.calls["answer"] == 0 and a.input_tokens is None


# --- CLI ---------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    from docqa.cli import main

    monkeypatch.setenv("DOCQA_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("DOCQA_EMBEDDER", "hash")
    monkeypatch.setenv("DOCQA_RERANK", "0")
    main(["ingest", str(ROOT / "evals/fixture_corpus")])
    lines = (ROOT / "evals/sample.jsonl").read_text(encoding="utf-8").splitlines()[:3]
    evalfile = tmp_path / "three.jsonl"
    evalfile.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(usages: list, *flags: str) -> tuple[str, UsageClient]:
        client = UsageClient(usages)
        monkeypatch.setitem(sys.modules, "anthropic", NS(Anthropic=lambda: client))
        capsys.readouterr()
        main(["eval", str(evalfile), "--answers", *flags])
        return capsys.readouterr().out, client

    run.tmp = tmp_path
    run.evalfile = evalfile
    return run


def _last(out: str) -> str:
    return out.rstrip("\n").splitlines()[-1]


def test_usage_line_totals_counted_pairs(cli):
    out, client = cli([_u(120, 30), _u(80, 20), NO_USAGE], "--usage")
    assert client.calls["answer"] == 3
    assert _last(out) == "usage: calls=3 input_tokens=200 output_tokens=50 unreported=1"


@pytest.mark.parametrize("bad", [_u(True, 40), _u(-5, 40), NS(input_tokens=40), NS(output_tokens=40)])
def test_bad_usage_adds_nothing(cli, bad):
    out, _ = cli([_u(120, 30), _u(80, 20), bad], "--usage")
    assert _last(out) == "usage: calls=3 input_tokens=200 output_tokens=50 unreported=1"


def test_no_hit_question_adds_no_call(cli, monkeypatch):
    from docqa.pipeline import Assistant

    real = Assistant.search
    first = json.loads(cli.evalfile.read_text(encoding="utf-8").splitlines()[0])["question"]
    monkeypatch.setattr(Assistant, "search", lambda self, q, *a, **kw: [] if q == first else real(self, q, *a, **kw))
    out, client = cli([_u(120, 30), _u(80, 20)], "--usage")
    assert client.calls["answer"] == 2
    assert _last(out) == "usage: calls=2 input_tokens=200 output_tokens=50 unreported=0"


def test_without_usage_output_and_out_unchanged(cli):
    usages = [_u(120, 30), _u(80, 20), NO_USAGE]
    plain, _ = cli(list(usages), "--out", str(cli.tmp / "plain.json"))
    flagged, _ = cli(list(usages), "--usage", "--out", str(cli.tmp / "flagged.json"))
    assert "usage:" not in plain
    assert flagged == plain + "usage: calls=3 input_tokens=200 output_tokens=50 unreported=1\n"
    assert (cli.tmp / "plain.json").read_bytes() == (cli.tmp / "flagged.json").read_bytes()
    res = json.loads((cli.tmp / "flagged.json").read_text(encoding="utf-8"))
    keys = set(res["summary"]) | {k for r in res["rows"] for k in r}
    assert not any("token" in k or "usage" in k for k in keys)


def test_judge_usage_not_counted(cli):
    out, client = cli([_u(120, 30), _u(80, 20), NO_USAGE], "--judge", "--usage")
    assert client.calls["judge"] > 0
    assert _last(out) == "usage: calls=3 input_tokens=200 output_tokens=50 unreported=1"


def test_usage_needs_answers(cli):
    from docqa.cli import main

    with pytest.raises(SystemExit) as e:
        main(["eval", str(cli.evalfile), "--usage"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        main(["eval", str(cli.evalfile), "--usage", "--ablate"])
    assert e.value.code == 2


def test_usage_help_says_judge_not_counted(capsys):
    from docqa.cli import main

    with pytest.raises(SystemExit):
        main(["eval", "--help"])
    help_text = "".join(capsys.readouterr().out.split())  # argparse wraps lines, even at hyphens
    assert "judgeandquery-rewritecallsnotcounted" in help_text
