"""Offline tests: no model downloads, no API key. Uses the hash embedder and a fake LLM."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa.answer import NOT_FOUND, answer, parse_citations  # noqa: E402
from docqa.chunking import chunk_page  # noqa: E402
from docqa.config import Settings  # noqa: E402
from docqa.evaluate import load_evalset, run_eval  # noqa: E402
from docqa.judge import JUDGE_SYSTEM, judge, parse_verdict  # noqa: E402
from docqa.loaders import Page  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402
from docqa.retrieve import rrf  # noqa: E402


@pytest.fixture(scope="session")
def assistant(tmp_path_factory):
    corpus = tmp_path_factory.mktemp("corpus")
    subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_corpus.py"), str(corpus), "2"], check=True)
    s = Settings(index_dir=tmp_path_factory.mktemp("idx"), embedder="hash", rerank=False)
    a = Assistant(s)
    stats = a.ingest(corpus, log=lambda *_: None)
    assert stats["failed"] == 0 and stats["chunks"] > 50
    return a


class FakeClient:
    """Stands in for anthropic.Anthropic(); returns a canned reply."""

    def __init__(self, reply: str):
        self.messages = SimpleNamespace(create=lambda **kw: SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)]))


def test_chunks_stay_on_one_page_and_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_page(Page("d1", "doc.pdf", 3, text), chunk_words=150, overlap_words=20)
    assert len(chunks) > 2
    assert all(c.page == 3 for c in chunks)
    assert chunks[1].text.split()[:5] == chunks[0].text.split()[-20:][:5]  # overlap carried over
    assert chunks[0].embed_text.startswith("Document: doc.pdf")


def test_rrf_rewards_agreement():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert max(scores, key=scores.get) in {"a", "b"}
    assert scores["d"] < scores["a"]


def test_reingest_skips_known_files(assistant, tmp_path):
    f = tmp_path / "note.txt"
    f.write_text("The office plant is watered on Fridays.")
    assert assistant.ingest(tmp_path, log=lambda *_: None)["files"] == 1
    assert assistant.ingest(tmp_path, log=lambda *_: None)["skipped"] == 1


def test_finds_refund_policy_page(assistant):
    hits = assistant.search("How many days do customers have to return items for a refund?")
    assert any(h.chunk.doc_name == "Refund_Policy_2026.pdf" and h.chunk.page == 4 for h in hits)


def test_retrieval_eval_floor(assistant):
    res = run_eval(assistant, load_evalset(ROOT / "evals/sample.jsonl"))
    assert res["summary"]["hit@k"] >= 0.8, res["summary"]


def test_citations_validated(assistant):
    hits = assistant.search("What is the 401(k) match?")
    cites, invalid = parse_citations("Match is 100% of the first 4% [1]. Also [9].", hits)
    assert [c.n for c in cites] == [1] and invalid == [9]


def test_answer_with_fake_llm(assistant):
    hits = assistant.search("payment terms Cascade")
    ans = answer("payment terms?", hits, "fake", client=FakeClient("Net 45 days from receipt [1]."))
    assert ans.grounded and ans.citations[0].doc_name == hits[0].chunk.doc_name


def test_refusal_counts_as_grounded(assistant):
    hits = assistant.search("dogs in the office")
    ans = answer("dogs?", hits, "fake", client=FakeClient(NOT_FOUND))
    assert ans.grounded and not ans.citations


def test_doc_ids_survive_regeneration(tmp_path):
    """Regenerated PDFs/DOCX get new timestamps; ids come from text, so they must not change."""
    from docqa.loaders import iter_files, load_file

    ids = []
    for run in ("a", "b"):
        out = tmp_path / run
        subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_corpus.py"), str(out), "1"], check=True,
                       stdout=subprocess.DEVNULL)
        ids.append({p.name: load_file(p)[0].doc_id for p in iter_files(out)})
    assert ids[0] == ids[1]


def test_retrieval_is_repeatable(assistant, tmp_path_factory):
    """Two fresh indexes of the same corpus return identical rankings."""
    corpus = tmp_path_factory.mktemp("corpus2")
    subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_corpus.py"), str(corpus), "2"], check=True,
                   stdout=subprocess.DEVNULL)
    runs = []
    for _ in range(2):
        a = Assistant(Settings(index_dir=tmp_path_factory.mktemp("idx"), embedder="hash", rerank=False))
        a.ingest(corpus, log=lambda *_: None)
        runs.append([h.chunk.chunk_id for h in a.search("refund policy for annual plans")])
    assert runs[0] == runs[1] and runs[0]


def test_reingest_skips_regenerated_corpus(assistant, tmp_path):
    corpus = tmp_path / "c"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_corpus.py"), str(corpus), "1"], check=True,
                   stdout=subprocess.DEVNULL)
    a = Assistant(Settings(index_dir=tmp_path / "idx", embedder="hash", rerank=False))
    first = a.ingest(corpus, log=lambda *_: None)
    again = a.ingest(corpus, log=lambda *_: None)
    assert first["files"] > 0 and again["files"] == 0 and again["skipped"] == first["files"]


def test_old_index_requires_reset(tmp_path):
    import json

    (tmp_path / "idx").mkdir()
    (tmp_path / "idx" / "meta.json").write_text(json.dumps({"embedder": "hash"}))
    with pytest.raises(RuntimeError, match="--reset"):
        Assistant(Settings(index_dir=tmp_path / "idx", embedder="hash", rerank=False))
    Assistant(Settings(index_dir=tmp_path / "idx", embedder="hash", rerank=False), reset=True)


def test_identical_text_files_stay_separate(tmp_path):
    from docqa.loaders import load_file

    for n in ("a.txt", "b.txt"):
        (tmp_path / n).write_text("Same policy text in both files.", encoding="utf-8")
    assert load_file(tmp_path / "a.txt")[0].doc_id != load_file(tmp_path / "b.txt")[0].doc_id


# --- T2: faithfulness judge -------------------------------------------------


class RoutingClient:
    """Fake client that answers as the answerer or the judge, depending on the system prompt.
    Judge replies are handed out in order, cycling."""

    def __init__(self, answer_reply: str, judge_replies: list[str]):
        self.answer_reply, self.judge_replies, self.calls = answer_reply, judge_replies, {"answer": 0, "judge": 0}
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        role = "judge" if kw["system"] == JUDGE_SYSTEM else "answer"
        reply = self.judge_replies[self.calls["judge"] % len(self.judge_replies)] if role == "judge" else self.answer_reply
        self.calls[role] += 1
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)])


class ExplodingClient:
    def __init__(self):
        self.messages = SimpleNamespace(create=self._boom)

    def _boom(self, **kw):
        raise AssertionError("the judge must not call the LLM here")


@pytest.mark.parametrize("verdict", ["SUPPORTED", "PARTIAL", "UNSUPPORTED"])
def test_judge_returns_each_verdict(assistant, verdict):
    hits = assistant.search("payment terms Cascade")
    ans = answer("payment terms?", hits, "fake", client=FakeClient("Net 45 days from receipt [1]."))
    j = judge(ans, "fake", client=FakeClient(f"VERDICT: {verdict}"))
    assert j.judged and j.verdict == verdict


@pytest.mark.parametrize("reply", ["", "I think it looks fine.", "VERDICT: SUPPORTED or maybe PARTIAL", "VERDICT: MOSTLY",
                                   "VERDICT: NOT SUPPORTED", "Partially supported", "SUPPORTED"])
def test_judge_malformed_reply_has_no_verdict(assistant, reply):
    hits = assistant.search("payment terms Cascade")
    ans = answer("payment terms?", hits, "fake", client=FakeClient("Net 45 days from receipt [1]."))
    j = judge(ans, "fake", client=FakeClient(reply))
    assert j.judged and j.verdict is None


def test_parse_verdict_reads_only_the_verdict_line():
    assert parse_verdict("VERDICT: UNSUPPORTED") == "UNSUPPORTED"
    assert parse_verdict("\nverdict: partial\n") == "PARTIAL"
    assert parse_verdict("**VERDICT:** SUPPORTED.") == "SUPPORTED"
    assert parse_verdict("VERDICT: SUPPORTED (every claim is backed)") == "SUPPORTED"
    assert parse_verdict("VERDICT: NOT SUPPORTED") is None
    assert parse_verdict("Partially supported\nVERDICT: SUPPORTED") is None


def test_judge_skips_refusal_and_flags_uncited(assistant):
    hits = assistant.search("dogs in the office")
    refusal = answer("dogs?", hits, "fake", client=FakeClient(NOT_FOUND))
    assert judge(refusal, "fake", client=ExplodingClient()).judged is False
    uncited = answer("dogs?", hits, "fake", client=FakeClient("Dogs are welcome on Fridays."))
    j = judge(uncited, "fake", client=ExplodingClient())
    assert j.judged and j.verdict == "UNSUPPORTED"


def test_eval_judge_reports_supported_share(assistant):
    items = load_evalset(ROOT / "evals/sample.jsonl")[:8]
    client = RoutingClient("See the policy [1].", ["VERDICT: SUPPORTED", "VERDICT: PARTIAL", "VERDICT: UNSUPPORTED", "no idea"])
    res = run_eval(assistant, items, with_answers=True, client=client, judge=True)
    s = res["summary"]
    assert s["verdicts"] == {"SUPPORTED": 2, "PARTIAL": 2, "UNSUPPORTED": 2, "invalid": 2}
    assert s["supported"] == 0.25
    assert [r["verdict"] for r in res["rows"][:4]] == ["SUPPORTED", "PARTIAL", "UNSUPPORTED", None]
    assert client.calls == {"answer": 8, "judge": 8}


def test_eval_without_judge_makes_no_judge_calls(assistant):
    items = load_evalset(ROOT / "evals/sample.jsonl")[:4]
    client = RoutingClient("See the policy [1].", ["VERDICT: SUPPORTED"])
    res = run_eval(assistant, items, with_answers=True, client=client)
    assert client.calls["judge"] == 0
    assert "supported" not in res["summary"] and "verdicts" not in res["summary"]
    assert all("verdict" not in r for r in res["rows"])


@pytest.fixture
def cli_index(tmp_path, monkeypatch):
    from docqa.cli import main

    monkeypatch.setenv("DOCQA_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("DOCQA_EMBEDDER", "hash")
    monkeypatch.setenv("DOCQA_RERANK", "0")
    main(["ingest", str(ROOT / "evals/fixture_corpus")])
    return tmp_path


def test_cli_eval_without_judge_unchanged(cli_index, capsys):
    import json

    from docqa.cli import main

    capsys.readouterr()
    main(["eval", str(ROOT / "evals/sample.jsonl")])
    out = capsys.readouterr().out
    assert "VERDICT" not in out and "supported" not in out
    summary = json.loads(out[out.index("{"):])
    assert set(summary) == {"questions", "hit@k", "mrr"}


def test_cli_judge_needs_answers(cli_index):
    from docqa.cli import main

    with pytest.raises(SystemExit) as e:
        main(["eval", str(ROOT / "evals/sample.jsonl"), "--judge"])
    assert e.value.code == 2


def test_cli_eval_with_judge(cli_index, capsys, monkeypatch):
    import json

    from docqa.cli import main

    client = RoutingClient("See the policy [1].", ["VERDICT: SUPPORTED"])
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda: client))
    evalfile = cli_index / "two.jsonl"
    evalfile.write_text("\n".join((ROOT / "evals/sample.jsonl").read_text(encoding="utf-8").splitlines()[:2]) + "\n")
    capsys.readouterr()
    main(["eval", str(evalfile), "--answers", "--judge"])
    out = capsys.readouterr().out
    assert out.count("[SUPPORTED]") == 2
    summary = json.loads(out[out.index("{"):])
    assert summary["supported"] == 1.0 and summary["verdicts"]["SUPPORTED"] == 2


# --- T4: tables in Word files ---------------------------------------------------------


def _docx_with_table(path: Path, rows: list[list[str]], before: str = "Intro paragraph.", after: str = "Closing paragraph.") -> Path:
    import docx

    d = docx.Document()
    d.add_paragraph(before)
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            t.cell(r, c).text = val
    d.add_paragraph(after)
    d.save(str(path))
    return path


def _docx_chunks(path: Path):
    from docqa.loaders import load_file

    return [c for page in load_file(path) for c in chunk_page(page)]


def test_docx_table_rows_are_lines_in_one_chunk(tmp_path):
    rows = [["Plan", "Deductible", "Copay"], ["Bronze", "$6,000", "$40"], ["Gold", "$1,500", "$20"]]
    chunks = _docx_chunks(_docx_with_table(tmp_path / "plans.docx", rows))
    lines = [" | ".join(r) for r in rows]
    holders = [c for c in chunks if lines[0] in c.text.split("\n")]
    assert len(holders) == 1
    chunk_lines = holders[0].text.split("\n")
    for line in lines:
        assert line in chunk_lines


def test_docx_table_keeps_document_order(tmp_path):
    from docqa.loaders import load_file

    filler = "Filler sentence about leave policy. " * 80  # ~2,900 chars: fills the first page
    path = _docx_with_table(tmp_path / "order.docx", [["a", "b"], ["c", "d"]], "Before table. " + filler, "After table. " + filler)
    pages = load_file(path)
    text = "\n".join(p.text for p in pages)
    assert text.index("Before table.") < text.index("a | b") < text.index("c | d") < text.index("After table.")
    table_page = next(p for p in pages if "a | b" in p.text)
    assert "Before table." in table_page.text and "c | d" in table_page.text
    assert len(pages) > 1 and "After table." not in table_page.text


def test_docx_table_merged_and_multiline_cells(tmp_path):
    import docx
    from docqa.loaders import load_file

    d = docx.Document()
    t = d.add_table(rows=2, cols=3)
    t.cell(0, 0).merge(t.cell(0, 1)).text = "Merged header"
    t.cell(0, 2).text = "Notes"
    t.cell(1, 0).text, t.cell(1, 1).text = "x", "y"
    t.cell(1, 2).text = "line one\nline two"
    d.save(str(tmp_path / "merged.docx"))
    lines = load_file(tmp_path / "merged.docx")[0].text.split("\n")
    assert "Merged header | Notes" in lines
    assert "x | y | line one line two" in lines


def test_long_docx_table_splits_between_rows(tmp_path):
    rows = [["Header A", "Header B"]] + [[f"row{i} " + "word " * 10, f"value{i}"] for i in range(60)]
    chunks = _docx_chunks(_docx_with_table(tmp_path / "long.docx", rows))
    expected = {" | ".join(" ".join(c.split()) for c in r) for r in rows}
    found = {line for c in chunks for line in c.text.split("\n") if line in expected}
    assert found == expected
    assert len(chunks) > 1
    # the overlap carried into the next chunk keeps whole rows: no line splices two rows
    table_lines = [line for c in chunks for line in c.text.split("\n") if " | " in line]
    assert all(line in expected for line in table_lines)


def test_table_then_paragraph_overlap_never_flattens_rows(tmp_path):
    # a long table, a short paragraph after it in the same chunk, then body text that forces
    # a flush: the overlap must carry whole rows, never the table flattened onto one line
    import docx

    rows = [["Item", "Limit"]] + [[f"item{i} alpha beta", f"limit{i} gamma"] for i in range(25)]
    expected = {" | ".join(r) for r in rows}
    d = docx.Document()
    t = d.add_table(rows=len(rows), cols=2)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            t.cell(r, c).text = val
    d.add_paragraph("Short note after the table.")
    d.add_paragraph("Body sentence about the claims process. " * 30)
    d.save(str(tmp_path / "mixed.docx"))
    chunks = _docx_chunks(tmp_path / "mixed.docx")
    assert len(chunks) > 1
    assert any(r in chunks[1].text.split("\n") for r in expected)  # the overlap kept rows
    for c in chunks:
        for line in c.text.split("\n"):
            if " | " in line:
                assert line in expected, line


def test_overlap_tail_mixes_rows_and_prose_by_line():
    from docqa.chunking import _overlap_tail

    tail = _overlap_tail(["intro words", "a | b\nc | d", "short note here"], 40)
    assert tail.split("\n") == ["intro words", "a | b", "c | d", "short note here"]
    # prose only: the last overlap words, flattened as before
    assert _overlap_tail(["one two three", "four five"], 3) == "three four five"
    # a whole row is kept even when it fills the budget, and nothing older is cut into
    assert _overlap_tail(["x y z w", "p | q r"], 4) == "p | q r"


# --- T8: retrieval ablation table -----------------------------------------------------

from docqa.evaluate import ablation_table, run_ablation  # noqa: E402

ABLATION_ITEMS = [
    {"question": "What does form QX-7741 require before filing?", "doc": "form_codes"},  # exact code: BM25 only
    {"question": "Which permit covers what? ZR-118", "doc": "permit_codes"},
    {"question": "who are we and what do we do", "doc": "about_us"},  # all stopwords: vector side only
]


@pytest.fixture(scope="module")
def ablation_assistant(tmp_path_factory):
    corpus = tmp_path_factory.mktemp("ablation_corpus")
    (corpus / "form_codes.txt").write_text("Form QX-7741 needs a notarized signature before filing.", encoding="utf-8")
    (corpus / "permit_codes.txt").write_text("Permit ZR-118 covers signs taller than two meters.", encoding="utf-8")
    (corpus / "about_us.txt").write_text("Who we are and what we do: we are here for you.", encoding="utf-8")
    for i in range(8):
        (corpus / f"filing_guide_{i}.txt").write_text(
            f"Guide {i}: what does the filing form require? What does each form require before filing? "
            "The form requires review. Which permit covers what?", encoding="utf-8")
        (corpus / f"staff_{i}.txt").write_text(f"Staff note {i}: lunch is served at noon in room {i}.", encoding="utf-8")
    a = Assistant(Settings(index_dir=tmp_path_factory.mktemp("ablation_idx"), embedder="hash", rerank=False))
    assert a.ingest(corpus, log=lambda *_: None)["failed"] == 0
    return a


def test_ablation_each_retriever_finds_what_the_other_misses(ablation_assistant):
    ranks = {m: [r["rank"] for r in run_eval(ablation_assistant, ABLATION_ITEMS, mode=m)["rows"]]
             for m in ("vector", "keyword", "hybrid")}
    assert ranks["keyword"][0] == 1 and ranks["vector"][0] is None  # only BM25 finds the exact form code
    assert ranks["vector"][2] == 1 and ranks["keyword"][2] is None  # only the vector side finds it
    assert all(r is not None for r in ranks["hybrid"])  # fusion finds every one


def test_ablation_table_rows_differ(ablation_assistant):
    rows = run_ablation(ablation_assistant, ABLATION_ITEMS)
    assert [r["mode"] for r in rows] == ["vector", "keyword", "hybrid"]
    assert len({(r["hit@k"], r["mrr"]) for r in rows}) == 3
    assert ablation_table(rows, 6) == (
        "| retrieval | hit@6 | MRR |\n"
        "|---|---|---|\n"
        "| vector only | 0.667 | 0.444 |\n"
        "| keyword only (BM25) | 0.667 | 0.667 |\n"
        "| hybrid (RRF) | 1.000 | 0.733 |"
    )
    assert ablation_table([{"mode": "hybrid", "hit@k": None, "mrr": None}], 4).endswith("| hybrid (RRF) | n/a | n/a |")


def test_ablation_default_retrieval_unchanged(assistant):
    items = load_evalset(ROOT / "evals/sample.jsonl")
    assert run_eval(assistant, items) == run_eval(assistant, items, mode="hybrid")
    q = "How many days do customers have to return items for a refund?"
    assert [(h.chunk.chunk_id, h.score) for h in assistant.search(q)] == [
        (h.chunk.chunk_id, h.score) for h in assistant.search(q, mode="hybrid")]
    with pytest.raises(ValueError):
        assistant.search(q, mode="bm25")


def test_cli_eval_ablate(cli_index, capsys):
    import json

    from docqa.cli import main

    out_file = cli_index / "ablation.json"
    capsys.readouterr()
    main(["eval", str(ROOT / "evals/sample.jsonl"), "--ablate", "--out", str(out_file)])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "| retrieval | hit@6 | MRR |" and len(lines) == 5
    assert [l.split("|")[1].strip() for l in lines[2:]] == ["vector only", "keyword only (BM25)", "hybrid (RRF)"]
    saved = json.loads(out_file.read_text(encoding="utf-8"))["ablation"]
    assert saved[2]["hit@k"] == 0.938 and saved[2]["mrr"] == 0.815  # hybrid row equals the gated scores
    with pytest.raises(SystemExit) as e:
        main(["eval", str(ROOT / "evals/sample.jsonl"), "--ablate", "--answers"])
    assert e.value.code == 2
