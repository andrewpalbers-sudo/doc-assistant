"""T22: superseded documents are marked in the prompt, counted in evals, and kept in the index. Offline only."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa import pipeline  # noqa: E402
from docqa.answer import answer, format_sources  # noqa: E402
from docqa.chunking import Chunk  # noqa: E402
from docqa.config import Settings  # noqa: E402
from docqa.evaluate import load_evalset, run_eval  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402
from docqa.retrieve import Hit  # noqa: E402
from docqa.superseded import SupersedeError  # noqa: E402

PAIRS = {"a_old.txt": "a_new.txt"}
# Recorded on main before T22: format_sources for the two hits built by _two_hits().
MAIN_SOURCES = ("[1] (file: a_old.txt, page 1)\nReturns within 30 days.\n\n"
                "[2] (file: a_new.txt, page 2)\nReturns within 45 days.")
# Recorded on main before T22: `run_eval` summaries without answers, fixture corpus, hash embedder.
MAIN_SUMMARIES = {
    "sample": '{"context_precision": 0.354, "hit@k": 0.938, "mrr": 0.815, "questions": 19}',
    "hard": '{"context_precision": 0.135, "hit@k": 0.812, "mrr": 0.661, "questions": 20}',
}


class RecordingClient:
    """Fake LLM: returns a canned reply and keeps every prompt it was sent. It never sees the pairs file."""

    def __init__(self, reply: str):
        self.prompts: list[str] = []

        def create(**kw):
            self.prompts.append(kw["system"] + "\n" + kw["messages"][0]["content"])
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)])

        self.messages = SimpleNamespace(create=create)


def _hit(name: str, page: int, text: str, i: int) -> Hit:
    return Hit(Chunk(f"c{i}", f"d{i}", name, page, text, text), 1.0, i, i)


def _two_hits() -> list[Hit]:
    return [_hit("a_old.txt", 1, "Returns within 30 days.", 1), _hit("a_new.txt", 2, "Returns within 45 days.", 2)]


def _header(prompt: str, n: int) -> str:
    return next(line for line in prompt.splitlines() if line.startswith(f"[{n}] (file:"))


# ---------- prompt headers ----------

def test_old_source_names_its_replacement_when_both_are_shown():
    client = RecordingClient("Returns are accepted within 45 days [2].")
    answer("How long for returns?", _two_hits(), "m", client=client, superseded=PAIRS)
    prompt = client.prompts[0]
    assert _header(prompt, 1) == "[1] (file: a_old.txt, page 1) SUPERSEDED by a_new.txt"
    assert _header(prompt, 2) == "[2] (file: a_new.txt, page 2)"


def test_replacement_out_of_scope_is_never_named():
    client = RecordingClient("Returns within 30 days [1].")
    answer("How long?", _two_hits()[:1], "m", client=client, superseded=PAIRS)
    prompt = client.prompts[0]
    assert _header(prompt, 1) == "[1] (file: a_old.txt, page 1) SUPERSEDED"
    assert "a_new.txt" not in prompt


def test_name_that_only_contains_an_old_name_is_not_marked():
    hits = [_hit("xa_old.txt", 1, "Returns within 30 days.", 1), _hit("a_new.txt", 2, "45 days.", 2)]
    out = format_sources(hits, PAIRS)
    assert "SUPERSEDED" not in out


@pytest.mark.parametrize("pairs", [None, {}, {"other.txt": "a_new.txt"}])
def test_sources_unchanged_without_matching_pairs(pairs):
    assert format_sources(_two_hits()) == MAIN_SOURCES
    assert format_sources(_two_hits(), pairs) == MAIN_SOURCES


def test_cites_superseded_lists_only_old_cited_names():
    old = answer("q", _two_hits(), "m", client=RecordingClient("30 days [1]. Now 45 days [2]."), superseded=PAIRS)
    assert old.cites_superseded == ["a_old.txt"]
    new = answer("q", _two_hits(), "m", client=RecordingClient("45 days [2]."), superseded=PAIRS)
    assert new.cites_superseded == []
    no_pairs = answer("q", _two_hits(), "m", client=RecordingClient("30 days [1]."))
    assert no_pairs.cites_superseded == []


# ---------- run_eval ----------

class StubAssistant:
    """Fixed hits per question; never given the item's expected doc. `superseded` is the recorded pairs."""

    def __init__(self, hits_by_question: dict[str, list[Hit]], superseded: dict[str, str] | None = None):
        self.hits_by_question = hits_by_question
        self.s = SimpleNamespace(llm_model="fake")
        if superseded is not None:
            self.superseded = superseded

    def search(self, question, client=None, mode="hybrid"):
        return list(self.hits_by_question[question])


def _eval_items() -> tuple[list[dict], dict[str, list[Hit]]]:
    """4 answerable items (only q1's hits put the old file at [1]) and 2 unanswerable ones (old file at [1])."""
    items = [{"question": f"q{i}", "doc": "a_new"} for i in range(1, 5)]
    items += [{"question": f"u{i}", "answerable": False} for i in range(1, 3)]
    hits = {"q1": _two_hits()}
    hits.update({f"q{i}": _two_hits()[1:] for i in range(2, 5)})
    hits.update({f"u{i}": _two_hits() for i in range(1, 3)})
    return items, hits


def test_superseded_cited_counts_answerable_rows_only():
    items, hits = _eval_items()
    res = run_eval(StubAssistant(hits, PAIRS), items, with_answers=True, client=RecordingClient("Days [1]."))
    assert res["summary"]["superseded_cited"] == 0.25
    assert [r["cites_superseded"] for r in res["rows"]] == [True, False, False, False, True, True]


def test_superseded_cited_null_with_only_unanswerable_rows():
    items, hits = _eval_items()
    res = run_eval(StubAssistant(hits, PAIRS), items[4:], with_answers=True, client=RecordingClient("Days [1]."))
    assert res["summary"]["superseded_cited"] is None
    assert all(r["cites_superseded"] for r in res["rows"])


@pytest.mark.parametrize("pairs", [None, {}])
def test_no_pairs_gives_zero(pairs):
    items, hits = _eval_items()
    res = run_eval(StubAssistant(hits, pairs), items, with_answers=True, client=RecordingClient("Days [1]."))
    assert res["summary"]["superseded_cited"] == 0.0
    assert not any(r["cites_superseded"] for r in res["rows"])


def test_no_new_keys_without_answers():
    items, hits = _eval_items()
    res = run_eval(StubAssistant(hits, PAIRS), items)
    assert "superseded_cited" not in res["summary"]
    assert all("cites_superseded" not in r for r in res["rows"])


@pytest.fixture(scope="module")
def fixture_assistant(tmp_path_factory):
    a = Assistant(Settings(index_dir=tmp_path_factory.mktemp("fx"), embedder="hash", rerank=False))
    a.ingest(ROOT / "evals/fixture_corpus", log=lambda *_: None)
    return a


@pytest.mark.parametrize("name", ["sample", "hard"])
def test_fixture_summaries_without_answers_match_main(fixture_assistant, name):
    assert fixture_assistant.superseded == {}
    summary = run_eval(fixture_assistant, load_evalset(ROOT / f"evals/{name}.jsonl"))["summary"]
    assert json.dumps(summary, sort_keys=True) == MAIN_SUMMARIES[name]


# ---------- ingest and the index ----------

def _folder(root: Path, pairs=PAIRS, raw: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "a_old.txt").write_text("Returns are accepted within 30 days of purchase.")
    (root / "a_new.txt").write_text("Returns are accepted within 45 days of purchase.")
    (root / "a_newer.txt").write_text("Returns are accepted within 60 days of purchase.")
    if raw is not None:
        (root / "supersedes.json").write_text(raw)
    elif pairs is not None:
        (root / "supersedes.json").write_text(json.dumps(pairs))
    return root


def _assistant(index_dir: Path, reset: bool = False) -> Assistant:
    return Assistant(Settings(index_dir=index_dir, embedder="hash", rerank=False), reset=reset)


def test_ask_within_allowed_docs_hides_the_replacement(tmp_path):
    a = _assistant(tmp_path / "idx")
    a.ingest(_folder(tmp_path / "docs"), log=lambda *_: None)
    client = RecordingClient("Returns within 30 days [1].")
    ans = a.ask("How many days for returns?", client=client, allowed_docs=["a_old.txt"])
    prompt = client.prompts[-1]
    assert "(file: a_old.txt, page 1) SUPERSEDED\n" in prompt
    assert "a_new.txt" not in prompt and "a_newer.txt" not in prompt
    assert ans.cites_superseded == ["a_old.txt"]


def test_pairs_survive_a_new_assistant(tmp_path):
    _assistant(tmp_path / "idx").ingest(_folder(tmp_path / "docs"), log=lambda *_: None)
    a = _assistant(tmp_path / "idx")
    assert a.superseded == PAIRS
    client = RecordingClient("Returns within 30 days [1].")
    a.ask("How many days for returns?", client=client, allowed_docs=["a_old.txt", "a_new.txt"])
    assert "(file: a_old.txt, page 1) SUPERSEDED" in client.prompts[-1]


def test_second_ingest_replaces_the_pair_for_the_same_old_name(tmp_path):
    a = _assistant(tmp_path / "idx")
    a.ingest(_folder(tmp_path / "docs"), log=lambda *_: None)
    a.ingest(_folder(tmp_path / "docs2", {"a_old.txt": "a_newer.txt"}), log=lambda *_: None)
    saved = json.loads((tmp_path / "idx/superseded.json").read_text())
    assert saved == {"a_old.txt": "a_newer.txt"}
    assert _assistant(tmp_path / "idx").superseded == saved


def test_reset_without_pairs_file_clears_the_pairs(tmp_path, monkeypatch):
    from docqa.cli import main

    monkeypatch.setenv("DOCQA_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("DOCQA_EMBEDDER", "hash")
    monkeypatch.setenv("DOCQA_RERANK", "0")
    main(["ingest", str(_folder(tmp_path / "docs"))])
    assert json.loads((tmp_path / "idx/superseded.json").read_text()) == PAIRS
    main(["ingest", str(_folder(tmp_path / "plain", pairs=None)), "--reset"])
    path = tmp_path / "idx/superseded.json"
    assert not path.exists() or json.loads(path.read_text()) == {}
    assert _assistant(tmp_path / "idx").superseded == {}


def test_ingest_without_pairs_file_writes_nothing(tmp_path):
    a = _assistant(tmp_path / "idx")
    a.ingest(_folder(tmp_path / "docs", pairs=None), log=lambda *_: None)
    assert not (tmp_path / "idx/superseded.json").exists() and a.superseded == {}


MALFORMED = {
    "not_object": '["a_old.txt", "a_new.txt"]',
    "bad_json": '{"a_old.txt": ',
    "non_string_new": '{"a_old.txt": 3}',
    "empty_name": '{"": "a_new.txt"}',
    "path_name": '{"archive/a_old.txt": "a_new.txt"}',
    "self": '{"a_old.txt": "a_old.txt"}',
    "cycle": '{"a_old.txt": "a_new.txt", "a_new.txt": "a_newer.txt", "a_newer.txt": "a_old.txt"}',
}


def _snapshot(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def built_index(tmp_path_factory):
    base = tmp_path_factory.mktemp("built")
    _assistant(base / "idx").ingest(_folder(base / "docs"), log=lambda *_: None)
    return base / "idx"


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_malformed_pairs_exit_2_and_leave_index_untouched(case, reset, built_index, tmp_path, monkeypatch, capsys):
    from docqa.cli import main

    idx = tmp_path / "idx"
    shutil.copytree(built_index, idx)
    before = _snapshot(idx)
    monkeypatch.setenv("DOCQA_INDEX_DIR", str(idx))
    monkeypatch.setenv("DOCQA_EMBEDDER", "hash")
    monkeypatch.setenv("DOCQA_RERANK", "0")
    monkeypatch.setattr(pipeline, "load_file", lambda p: pytest.fail("a document was read"))
    folder = _folder(tmp_path / "bad", raw=MALFORMED[case])
    with pytest.raises(SystemExit) as e:
        main(["ingest", str(folder)] + (["--reset"] if reset else []))
    assert e.value.code == 2
    assert "supersedes.json" in capsys.readouterr().err
    assert _snapshot(idx) == before


@pytest.mark.parametrize("case", ["not_object", "self", "cycle"])
def test_assistant_ingest_raises_before_reading_documents(case, tmp_path, monkeypatch):
    a = _assistant(tmp_path / "idx")
    monkeypatch.setattr(pipeline, "load_file", lambda p: pytest.fail("a document was read"))
    with pytest.raises(SupersedeError):
        a.ingest(_folder(tmp_path / "bad", raw=MALFORMED[case]), log=lambda *_: None)
    assert a.superseded == {} and not (tmp_path / "idx/superseded.json").exists()


def test_pairs_file_is_never_ingested_as_a_document(tmp_path):
    a = _assistant(tmp_path / "idx")
    a.ingest(_folder(tmp_path / "docs"), log=lambda *_: None)
    assert "supersedes.json" not in a.index.documents()


def test_fixture_corpus_eval_with_answers_reports_superseded_cited(tmp_path, monkeypatch, capsys):
    from docqa.cli import main

    corpus = tmp_path / "corpus"
    shutil.copytree(ROOT / "evals/fixture_corpus", corpus)  # the real fixture corpus is protected
    (corpus / "supersedes.json").write_text(json.dumps({"Return_Policy_2023_OLD.pdf": "Refund_Policy_2026.pdf"}))
    monkeypatch.setenv("DOCQA_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("DOCQA_EMBEDDER", "hash")
    monkeypatch.setenv("DOCQA_RERANK", "0")
    main(["ingest", str(corpus)])
    client = RecordingClient("It is stated there [1].")
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda: client))
    capsys.readouterr()
    main(["eval", str(ROOT / "evals/hard.jsonl"), "--answers", "--out", str(tmp_path / "out.json")])
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{"):])
    res = json.loads((tmp_path / "out.json").read_text())
    items = load_evalset(ROOT / "evals/hard.jsonl")
    cited = [r["cites_superseded"] for r, it in zip(res["rows"], items) if it.get("answerable", True)]
    assert summary["superseded_cited"] == round(sum(cited) / len(cited), 3)
    assert 0 < summary["superseded_cited"] < 1  # the old policy is the top hit for some questions only
    assert any("SUPERSEDED by Refund_Policy_2026.pdf" in p or "SUPERSEDED\n" in p for p in client.prompts)


def test_pairs_file_with_a_bom_is_read(tmp_path):
    from docqa.superseded import load_pairs_file

    folder = _folder(tmp_path / "docs", pairs=None)
    (folder / "supersedes.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(PAIRS).encode())
    assert load_pairs_file(folder) == PAIRS
