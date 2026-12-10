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
from docqa.retrieve import retrieve, retrieve_multi, rrf  # noqa: E402
from docqa.rewrite import REWRITE_SYSTEM, needs_rewrite, parse_queries  # noqa: E402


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


# --- T3: query rewriting ----------------------------------------------------


class RewriteClient:
    """Fake client: replies to the rewrite prompt with canned queries, to anything else with an answer."""

    def __init__(self, rewrite_reply: str, answer_reply: str = "Net 45 days from receipt [1]."):
        self.rewrite_reply, self.answer_reply, self.calls = rewrite_reply, answer_reply, {"rewrite": 0, "answer": 0}
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        role = "rewrite" if kw["system"] == REWRITE_SYSTEM else "answer"
        self.calls[role] += 1
        reply = self.rewrite_reply if role == "rewrite" else self.answer_reply
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)])


def _snapshot(hits):
    return [(h.chunk.chunk_id, h.score, h.vector_rank, h.keyword_rank) for h in hits]


def test_parse_queries_strips_numbering_and_duplicates():
    reply = "1. refund window annual plan\n- How to request a refund\n\n* refund window annual plan\nrefunds\n\"refund fees\"\nextra one"
    assert parse_queries(reply, "refunds") == ["refund window annual plan", "How to request a refund", "refund fees"]
    assert parse_queries("", "refunds") == [] and parse_queries("refunds\n  \n", "refunds") == []
    assert parse_queries("word " * 25, "refunds") == []  # an essay is not a query


def test_needs_rewrite_only_for_short_questions():
    assert needs_rewrite("refunds", 6) and needs_rewrite("payment terms Cascade", 6)
    assert not needs_rewrite("How many days do customers have to return items for a refund?", 6)
    assert not needs_rewrite("   ", 6)


def test_rewrite_off_is_unchanged_and_makes_no_llm_call(assistant):
    assert assistant.s.rewrite is False  # off by default
    for q in ("refunds", "401k", "How many days do customers have to return items for a refund?"):
        plain = retrieve(assistant.index, q, assistant.s.top_k, assistant.s.candidates, assistant.reranker)
        assert _snapshot(assistant.search(q, client=ExplodingClient())) == _snapshot(plain)
        assert assistant.search_queries(q, client=ExplodingClient()) == [q]


def test_rewritten_queries_are_fused(assistant, monkeypatch):
    monkeypatch.setattr(assistant.s, "rewrite", True)
    client = RewriteClient("- 401(k) employer match\n- Cascade payment terms net days")
    queries = assistant.search_queries("refunds", client=client)
    assert queries == ["refunds", "401(k) employer match", "Cascade payment terms net days"]
    hits = assistant.search("refunds", client=client)
    assert client.calls["rewrite"] == 2
    assert _snapshot(hits) == _snapshot(retrieve_multi(assistant.index, queries, assistant.s.top_k, assistant.s.candidates))
    # fusion pulls in passages that only the rewrites find
    plain = {h.chunk.chunk_id for h in retrieve(assistant.index, "refunds", assistant.s.top_k)}
    assert {h.chunk.chunk_id for h in hits} - plain
    # scores are RRF over the vector and keyword rankings of all three queries
    rankings = [[c for c, _ in assistant.index.vector_search(q, assistant.s.candidates)] for q in queries]
    rankings += [[c for c, _ in assistant.index.keyword_search(q, assistant.s.candidates)] for q in queries]
    expected = rrf(rankings)
    assert all(h.score == expected[h.chunk.chunk_id] for h in hits)


def test_retrieve_multi_single_query_matches_retrieve(assistant):
    for q in ("refunds", "payment terms Cascade"):
        assert _snapshot(retrieve_multi(assistant.index, [q])) == _snapshot(retrieve(assistant.index, q))


def test_rewrite_skips_long_questions(assistant, monkeypatch):
    monkeypatch.setattr(assistant.s, "rewrite", True)
    q = "How many days do customers have to return items for a refund?"
    assert _snapshot(assistant.search(q, client=ExplodingClient())) == _snapshot(retrieve(assistant.index, q, assistant.s.top_k))


@pytest.mark.parametrize("reply", ["", "refunds", "1. REFUNDS\n- refunds", "word " * 30])
def test_unusable_rewrite_falls_back_to_plain_search(assistant, monkeypatch, reply):
    monkeypatch.setattr(assistant.s, "rewrite", True)
    client = RewriteClient(reply)
    hits = assistant.search("refunds", client=client)
    assert client.calls["rewrite"] == 1
    assert _snapshot(hits) == _snapshot(retrieve(assistant.index, "refunds", assistant.s.top_k))


def test_ask_uses_client_for_rewrite_and_answer(assistant, monkeypatch):
    monkeypatch.setattr(assistant.s, "rewrite", True)
    client = RewriteClient("Cascade payment terms\nnet days invoice")
    ans = assistant.ask("payment terms?", client=client)
    assert client.calls == {"rewrite": 1, "answer": 1}
    assert ans.grounded and ans.hits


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


# --- T9: numeric grounding check ------------------------------------------------------

from docqa.chunking import Chunk  # noqa: E402
from docqa.grounding import normalize_number, split_sentences, unsupported_numbers  # noqa: E402
from docqa.retrieve import Hit  # noqa: E402


def _hits(*passages: str) -> list[Hit]:
    return [Hit(Chunk(f"c{i}", f"d{i}", f"doc{i}.pdf", i, p, p), 1.0, i, i) for i, p in enumerate(passages, 1)]


def _ask(reply: str, *passages: str):
    return answer("q?", _hits(*passages), "fake", client=FakeClient(reply))


class SequenceClient:
    """Returns the given replies in order, one per call."""

    def __init__(self, replies: list[str]):
        it = iter(replies)
        self.messages = SimpleNamespace(create=lambda **kw: SimpleNamespace(content=[SimpleNamespace(type="text", text=next(it))]))


def test_numbers_supported_figure():
    ans = _ask("Refunds are issued within 30 days of purchase [1].", "Refunds are issued within 30 days of purchase.")
    assert ans.unsupported_numbers == [] and ans.grounded


def test_numbers_absent_from_cited_passage():
    ans = _ask("Refunds are issued within 45 days [1].", "Refunds are issued within 30 days of purchase.")
    assert ans.unsupported_numbers == ["45"]
    assert ans.grounded  # citation checks are unchanged; the number check is separate


def test_numbers_match_across_formats():
    passage = "The late fee is 1200 dollars. The match is 4 percent. The deposit is $750.00."
    ans = _ask("The late fee is $1,200 [1]. The match is 4% [1]. The deposit is 750 [1].", passage)
    assert ans.unsupported_numbers == []
    assert normalize_number("1,200.00") == normalize_number("1200") == "1200"
    assert normalize_number("0.50") == "0.5" and normalize_number("100") == "100"


def test_numbers_refusal_has_none():
    ans = _ask(NOT_FOUND, "Office hours are 9 to 5.")
    assert ans.unsupported_numbers == [] and not ans.citations


def test_numbers_sentence_citing_several_passages():
    passages = ("The deposit is $500.", "Monthly rent is $1,800.", "Parking costs $75 a month.")
    ans = _ask("The deposit is $500 and rent is $1,800 [1][2].", *passages)
    assert ans.unsupported_numbers == []
    ans = _ask("The deposit is $500, rent is $1,800 and parking is $75 [1][2].", *passages)
    assert ans.unsupported_numbers == ["75"]  # only in passage 3, which this sentence does not cite


def test_numbers_checked_per_sentence_not_per_answer():
    passages = ("The deposit is $500.", "Parking costs $75 a month.")
    ans = _ask("The deposit is $500 [1]. Parking is $75 [1]. See also [2].", *passages)
    assert ans.unsupported_numbers == ["75"]


def test_numbers_citation_placement_and_invalid_citations():
    passages = ("Net 45 days from receipt.",)
    assert _ask("Payment is due in 45 days. [1]", *passages).unsupported_numbers == []  # citation after the period
    assert _ask("Payment is due in 45 days [9].", *passages).unsupported_numbers == ["45"]  # no valid citation
    assert _ask("Payment is due in 45 days.", *passages).unsupported_numbers == ["45"]  # uncited sentence
    assert _ask("Terms are in the contract [1].", *passages).unsupported_numbers == []  # "[1]" is not a figure


def test_numbers_decimals_do_not_split_sentences():
    assert split_sentences("Rate is 2.5% [1].\nNext line [2]. [3]") == ["Rate is 2.5% [1].", "Next line [2]. [3]"]
    assert unsupported_numbers("Rate is 2.5% [1].", {1: "The rate is 2.50 percent."}) == []
    assert unsupported_numbers("Rate is 2.5% [1].", {1: "The rate is 25 percent."}) == ["2.5"]


def test_eval_reports_share_without_unsupported_numbers(assistant):
    items = [{"question": "refund window?", "doc": "refund"}, {"question": "late fee?", "doc": "refund"},
             {"question": "dogs?", "answerable": False}]
    client = SequenceClient(["Every policy applies [1].", "The fee is 987654321 dollars [1].", NOT_FOUND])
    res = run_eval(assistant, items, with_answers=True, client=client)
    assert [r["unsupported_numbers"] for r in res["rows"]] == [[], ["987654321"], []]
    assert res["summary"]["numbers"] == 0.5  # refusals are not counted


def test_cli_ask_warns_on_unsupported_numbers(cli_index, capsys, monkeypatch):
    from docqa.cli import main

    client = FakeClient("The fee is 987654321 dollars [1].")
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda: client))
    capsys.readouterr()
    main(["ask", "What is the late fee?"])
    assert "WARNING: numbers not found in the passages their sentence cites: ['987654321']" in capsys.readouterr().out
    client = FakeClient("See the policy [1].")
    main(["ask", "What is the late fee?"])
    assert "numbers not found" not in capsys.readouterr().out


def test_numbers_ignore_list_markers_and_abbreviations():
    passage = "The deposit is $500. Rent is $1,800, due on the 5th."
    ans = _ask("Key points:\n1. The deposit is $500 [1].\n2) Rent is $1,800 [1].\n- Due on day 5 [1].", passage)
    assert ans.unsupported_numbers == []
    assert _ask("Rent is due on day 5, e.g. by the 5th [1].", passage).unsupported_numbers == []
    assert _ask("Key points:\n1. The deposit is $600 [1].", passage).unsupported_numbers == ["600"]


# --- T8: retrieval ablation table ------------------------------------------------------

from docqa.evaluate import ablation_table, run_ablation  # noqa: E402
from docqa.retrieve import retrieve_mode  # noqa: E402

ABLATION_DOCS = {
    "motto.txt": "Our team motto is simple: we do what we say we will do, and we say what we do.",
    "forms.txt": "Tenants submit the annual inspection checklist on form 7Q2X to the front desk before March.",
    "intro.txt": "What is the form? The form is what it is. Form, form, form: what is a form and what is it for?",
    "faq.txt": "What form is it? It is the form. What is on the form is what the form is for.",
    "garden.txt": "The community garden opens in April and plots are assigned by lottery each spring.",
}
ABLATION_ITEMS = [
    {"question": "What is form 7Q2X?", "doc": "forms"},  # exact code: BM25 finds it, the vector side drowns in "what is form"
    {"question": "what we do", "doc": "motto"},  # only stopwords: BM25 has no terms, the vector side matches the phrase
    {"question": "Is it the 7Q2X form?", "doc": "forms"},  # the code again, in other words
    {"question": "When do garden plots open?", "doc": "garden"},  # both find it
    {"question": "Who repaints the moon?", "answerable": False},  # not scored
]


@pytest.fixture(scope="module")
def ablation_assistant(tmp_path_factory):
    corpus = tmp_path_factory.mktemp("ablation_corpus")
    for name, text in ABLATION_DOCS.items():
        (corpus / name).write_text(text, encoding="utf-8")
    a = Assistant(Settings(index_dir=tmp_path_factory.mktemp("ablation_idx"), embedder="hash", rerank=False, top_k=2))
    assert a.ingest(corpus, log=lambda *_: None)["files"] == len(ABLATION_DOCS)
    return a


def test_ablation_rows_differ_by_retriever(ablation_assistant):
    rows = {r["config"]: r for r in run_ablation(ablation_assistant, ABLATION_ITEMS)}
    assert list(rows) == ["vector", "keyword", "hybrid"]
    assert rows["vector"]["ranks"][:3] == [None, 1, None]  # vector misses the code, finds the stopword phrase
    assert rows["keyword"]["ranks"][:3] == [1, None, 1]  # BM25 finds the code, misses the stopword phrase
    assert None not in rows["hybrid"]["ranks"]  # fusion finds both
    assert all(len(r["ranks"]) == 4 for r in rows.values())  # unanswerable item left out
    assert [(r["hit@k"], r["mrr"]) for r in rows.values()] == [(0.5, 0.5), (0.75, 0.75), (1.0, 0.875)]


def test_ablation_table_markdown(ablation_assistant):
    table = ablation_table(run_ablation(ablation_assistant, ABLATION_ITEMS), 2)
    lines = table.splitlines()
    assert lines[0] == "| retrieval | hit@2 | MRR |" and lines[1] == "|---|---|---|"
    assert [l.split("|")[1].strip() for l in lines[2:]] == ["vector", "keyword", "hybrid"]
    assert lines[2:] == ["| vector | 0.500 | 0.500 |", "| keyword | 0.750 | 0.750 |", "| hybrid | 1.000 | 0.875 |"]
    assert ablation_table([{"config": "vector", "hit@k": None, "mrr": None}], 6).splitlines()[2] == "| vector | n/a | n/a |"


def test_ablation_hybrid_row_matches_default_eval(assistant):
    items = load_evalset(ROOT / "evals/sample.jsonl")
    hybrid = run_ablation(assistant, items)[2]
    summary = run_eval(assistant, items)["summary"]
    assert (hybrid["hit@k"], hybrid["mrr"]) == (summary["hit@k"], summary["mrr"])


def test_retrieve_mode_single_retrievers(ablation_assistant):
    idx = ablation_assistant.index
    vec = retrieve_mode(idx, "garden plots", "vector", 3)
    kw = retrieve_mode(idx, "garden plots", "keyword", 3)
    assert [h.vector_rank for h in vec] == list(range(1, len(vec) + 1)) and all(h.keyword_rank is None for h in vec)
    assert [h.keyword_rank for h in kw] == [1] and kw[0].vector_rank is None  # BM25 drops zero-score chunks
    hyb = retrieve_mode(idx, "garden plots", "hybrid", 3)
    assert [h.chunk.chunk_id for h in hyb] == [h.chunk.chunk_id for h in retrieve(idx, "garden plots", 3)]
    with pytest.raises(ValueError):
        retrieve_mode(idx, "garden plots", "rerank")


def test_cli_eval_ablate(cli_index, capsys, tmp_path):
    import json

    from docqa.cli import main

    capsys.readouterr()
    main(["eval", str(ROOT / "evals/sample.jsonl")])
    plain = capsys.readouterr().out
    out_file = tmp_path / "ablate.json"
    main(["eval", str(ROOT / "evals/sample.jsonl"), "--ablate", "--out", str(out_file)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("| retrieval | hit@") and len(lines) == 5
    summary = json.loads(plain[plain.index("{"):])
    assert lines[4] == f"| hybrid | {summary['hit@k']:.3f} | {summary['mrr']:.3f} |"
    assert [r["config"] for r in json.loads(out_file.read_text(encoding="utf-8"))] == ["vector", "keyword", "hybrid"]
    with pytest.raises(SystemExit) as e:
        main(["eval", str(ROOT / "evals/sample.jsonl"), "--ablate", "--answers"])
    assert e.value.code == 2
