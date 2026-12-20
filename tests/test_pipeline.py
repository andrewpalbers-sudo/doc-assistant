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
    assert set(summary) == {"questions", "hit@k", "mrr", "context_precision"}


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


# --- T10: hard eval set ---------------------------------------------------------------


def _fixture_pages() -> dict[str, dict[int, str]]:
    from docqa.loaders import iter_files, load_file

    return {f.name: {p.page: p.text for p in load_file(f)} for f in iter_files(ROOT / "evals/fixture_corpus")}


def test_hard_evalset_is_well_formed_and_grounded():
    items = load_evalset(ROOT / "evals/hard.jsonl")
    unanswerable = [i for i in items if i.get("answerable", True) is False]
    assert len(items) >= 12 and len(unanswerable) >= 3
    assert all(set(i) == {"question", "answerable"} for i in unanswerable)
    sample = {i["question"] for i in load_evalset(ROOT / "evals/sample.jsonl")}
    assert len({i["question"] for i in items}) == len(items) and not sample & {i["question"] for i in items}
    pages = _fixture_pages()
    for item in (i for i in items if i.get("answerable", True)):
        files = [name for name in pages if item["doc"].lower() in name.lower()]
        assert len(files) == 1, (item["question"], files)  # doc names exactly one fixture file
        text = pages[files[0]].get(item["page"])
        assert text is not None, (item["question"], files[0], item["page"])
        assert item["keywords"] and all(k in text for k in item["keywords"]), (item["question"], item["keywords"])


def test_hard_evalset_covers_known_weak_spots():
    items = [i for i in load_evalset(ROOT / "evals/hard.jsonl") if i.get("answerable", True)]
    tables = [i for i in items if i["doc"] == "Employee_Handbook" and i["page"] == 9]
    pages = _fixture_pages()["Employee_Handbook_2026.docx"][9]
    assert len(tables) >= 2 and all(any(k in line and " | " in line for line in pages.splitlines())
                                    for i in tables for k in i["keywords"])  # values sit in table rows
    assert any(i["doc"] == "Return_Policy_2023_OLD" for i in items)  # asked about the old policy on purpose
    assert sum(i["doc"] == "Refund_Policy_2026" and any(w in i["question"] for w in ("30 days", "14 business days"))
               for i in items) >= 2  # old figures in the question, current policy expected


def test_cli_eval_runs_hard_set(cli_index, capsys):
    import json

    from docqa.cli import main

    capsys.readouterr()
    main(["eval", str(ROOT / "evals/hard.jsonl")])
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{"):])
    assert summary["questions"] == len(load_evalset(ROOT / "evals/hard.jsonl"))
    unanswerable = sum(not i.get("answerable", True) for i in load_evalset(ROOT / "evals/hard.jsonl"))
    assert sum(line.startswith("  n/a  ") for line in out.splitlines()) == unanswerable
    assert 0.0 <= summary["hit@k"] <= 1.0

# --- T7: MCP server for search --------------------------------------------------------

import io  # noqa: E402
import json  # noqa: E402

from docqa.mcp_server import MCPServer, serve  # noqa: E402


@pytest.fixture(scope="module")
def mcp(tmp_path_factory):
    from reportlab.pdfgen import canvas

    corpus = tmp_path_factory.mktemp("mcp_corpus")
    c = canvas.Canvas(str(corpus / "Lease_Terms.pdf"))
    for text in ("Section 1. The tenant pays rent on the first day of each month.",
                 "Section 2. Pets: one cat or one dog under 30 pounds, with a pet deposit of 400 dollars.",
                 "Section 3. Either party may end the lease with 60 days written notice."):
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    (corpus / "parking.txt").write_text("Visitor parking is allowed in spaces marked V until 10 pm.", encoding="utf-8")
    a = Assistant(Settings(index_dir=tmp_path_factory.mktemp("mcp_idx"), embedder="hash", rerank=False))
    assert a.ingest(corpus, log=lambda *_: None)["failed"] == 0
    return MCPServer(a)


def _rpc(server, method, params=None, msg_id=1):
    msg = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        msg["params"] = params
    return server.handle(msg)


def _call(server, name, arguments):
    return _rpc(server, "tools/call", {"name": name, "arguments": arguments})["result"]


def test_mcp_initialize_and_list_tools(mcp):
    init = _rpc(mcp, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}})
    assert init["id"] == 1 and init["result"]["capabilities"] == {"tools": {}}
    assert init["result"]["protocolVersion"] == "2025-06-18" and init["result"]["serverInfo"]["name"] == "docqa"
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = {t["name"]: t for t in _rpc(mcp, "tools/list")["result"]["tools"]}
    assert set(tools) == {"search_documents", "list_documents", "get_page"}
    schema = tools["search_documents"]["inputSchema"]
    assert schema["required"] == ["query"] and schema["properties"]["k"]["maximum"] == 20
    assert schema["properties"]["k"]["minimum"] == 1 and schema["properties"]["query"]["type"] == "string"
    assert tools["list_documents"]["inputSchema"]["type"] == "object"
    assert all("Returns" in t["description"] for t in tools.values())


def test_mcp_search_returns_file_and_page(mcp):
    res = _call(mcp, "search_documents", {"query": "pet deposit for a dog", "k": 3})
    assert res["isError"] is False
    top = res["structuredContent"]["passages"][0]
    assert (top["file"], top["page"], top["rank"]) == ("Lease_Terms.pdf", 2, 1) and "400 dollars" in top["text"]
    assert len(res["structuredContent"]["passages"]) <= 3
    assert json.loads(res["content"][0]["text"]) == res["structuredContent"]
    default = _call(mcp, "search_documents", {"query": "notice to end the lease"})
    assert default["structuredContent"]["passages"][0]["page"] == 3


def test_mcp_list_documents(mcp):
    res = _call(mcp, "list_documents", {})
    assert res["structuredContent"] == {"documents": [{"file": "Lease_Terms.pdf", "pages": 3}, {"file": "parking.txt", "pages": 1}], "count": 2}
    assert _rpc(mcp, "tools/call", {"name": "list_documents"})["result"]["isError"] is False  # arguments omitted


@pytest.mark.parametrize("arguments, message", [
    ({"query": ""}, "must not be empty"),
    ({"query": "   "}, "must not be empty"),
    ({}, "query must be a string"),
    ({"query": 42}, "query must be a string"),
    ({"query": "rent", "k": 0}, "between 1 and 20"),
    ({"query": "rent", "k": 21}, "between 1 and 20"),
    ({"query": "rent", "k": "5"}, "k must be an integer"),
    ({"query": "rent", "k": 2.5}, "k must be an integer"),
    ({"query": "rent", "k": True}, "k must be an integer"),
    ({"query": "rent", "top": 3}, "unknown argument"),
])
def test_mcp_search_invalid_input_is_error_result(mcp, arguments, message):
    res = _call(mcp, "search_documents", arguments)
    assert res["isError"] is True and message in res["content"][0]["text"]
    assert "structuredContent" not in res


def test_mcp_protocol_errors(mcp):
    assert _call(mcp, "list_documents", {"x": 1})["isError"] is True
    assert _rpc(mcp, "tools/call", {"name": "search_documents", "arguments": ["rent"]})["result"]["isError"] is True
    assert _rpc(mcp, "tools/call", {"name": "delete_everything", "arguments": {}})["error"]["code"] == -32602
    assert _rpc(mcp, "resources/list")["error"]["code"] == -32601
    assert mcp.handle({"id": 3, "method": "ping"})["error"]["code"] == -32600  # missing jsonrpc
    assert mcp.handle([1, 2])["error"]["code"] == -32600
    assert _rpc(mcp, "ping", msg_id="abc") == {"jsonrpc": "2.0", "id": "abc", "result": {}}


def test_mcp_tool_crash_is_internal_error_not_exit(mcp, monkeypatch):
    def boom(*a, **kw):
        raise KeyError("index broke")

    monkeypatch.setattr(mcp.assistant, "search", boom)
    reply = _rpc(mcp, "tools/call", {"name": "search_documents", "arguments": {"query": "rent"}}, msg_id=9)
    assert reply == {"jsonrpc": "2.0", "id": 9, "error": {"code": -32603, "message": "internal error"}}


def test_mcp_serve_stdio_loop(mcp):
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "{not json",
        "",
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "search_documents", "arguments": {"query": "visitor parking", "k": 1}}}),
    ]
    out = io.StringIO()
    serve(mcp, io.StringIO("\n".join(lines) + "\n"), out)
    replies = [json.loads(l) for l in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, None, 2]
    assert replies[1]["error"]["code"] == -32700
    assert replies[2]["result"]["structuredContent"]["passages"][0]["file"] == "parking.txt"


def test_cli_mcp_command(cli_index, monkeypatch, capsys):
    from docqa.cli import main

    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_documents", "arguments": {}}}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(req) + "\n"))
    capsys.readouterr()
    main(["mcp"])
    reply = json.loads(capsys.readouterr().out)
    assert reply["result"]["structuredContent"]["count"] > 0


def test_mcp_bad_tool_names_and_versions(mcp):
    for name in (["x"], {"a": 1}, None, 7):
        assert _rpc(mcp, "tools/call", {"name": name, "arguments": {}})["error"]["code"] == -32602
    assert _rpc(mcp, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-06-18"
    assert _rpc(mcp, "initialize", {"protocolVersion": "2024-11-05"})["result"]["protocolVersion"] == "2024-11-05"
    assert _call(mcp, "search_documents", {"query": "rent", "k": 2.0})["isError"] is False


def test_mcp_serve_survives_hostile_lines(mcp, monkeypatch):
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": ["x"]}}),
        "[" * 100000,
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
    ]
    out = io.StringIO()
    serve(mcp, io.StringIO("\n".join(lines) + "\n"), out)
    replies = [json.loads(l) for l in out.getvalue().splitlines()]
    assert [r["error"]["code"] for r in replies[:2]] == [-32602, -32700]
    assert replies[2] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    def boom(message):
        raise RuntimeError("handler bug")

    monkeypatch.setattr(mcp, "handle", boom)
    out = io.StringIO()
    serve(mcp, io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 5, "method": "ping"}) + "\n"), out)
    assert json.loads(out.getvalue())["error"] == {"code": -32603, "message": "internal error"}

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


def test_ablation_modes_never_rewrite(ablation_assistant, monkeypatch):
    monkeypatch.setattr(ablation_assistant.s, "rewrite", True)
    q = "form QX-7741"  # short enough that hybrid search would ask the LLM for rewrites
    for mode in ("vector", "keyword"):
        hits = ablation_assistant.search(q, client=ExplodingClient(), mode=mode)
        assert [h.chunk.chunk_id for h in hits] == [h.chunk.chunk_id for h in ablation_assistant.search(q, mode=mode)]
    with pytest.raises(AssertionError):
        ablation_assistant.search(q, client=ExplodingClient())  # hybrid does rewrite, proving the flag is live


# ---------- T5: per-document access control ----------

class CiteAllClient:
    """Fake client that cites every source it was shown, so any passage it saw becomes a citation."""

    def __init__(self):
        self.calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls += 1
        n = kw["messages"][0]["content"].count(" (file: ")  # one "[i] (file: ..., page p)" header per source
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="See " + "".join(f"[{i}]" for i in range(1, n + 1)) + ".")])


ACL_QUESTIONS = [
    "What is our refund policy?",
    "How long do customers have to return an item for a full refund?",
    "What are the payment terms with Cascade?",
    "refunds",
]


def test_disallowed_document_never_in_hits_or_citations(assistant):
    allowed = ["Employee_Handbook_2026.docx", "Cascade_Textile_MSA.txt"]
    for q in ACL_QUESTIONS:
        unfiltered = {h.chunk.doc_name for h in assistant.search(q)}
        assert unfiltered - set(allowed), q  # without the filter, other documents do come up
        client = CiteAllClient()
        ans = assistant.ask(q, client=client, allowed_docs=allowed)
        assert client.calls == 1 and ans.hits and ans.citations
        assert len(ans.citations) == len(ans.hits) and not ans.invalid_citations
        assert {h.chunk.doc_name for h in ans.hits} <= set(allowed), q
        assert {c.doc_name for c in ans.citations} <= set(allowed), q


def test_access_filter_applies_before_top_k(assistant):
    # the refund question's best passages are in the refund policy; filtered out, the slots are refilled
    q = "What is our refund policy?"
    assert assistant.search(q)[0].chunk.doc_name == "Refund_Policy_2026.pdf"
    others = sorted(assistant.index.documents().keys() - {"Refund_Policy_2026.pdf"})
    hits = assistant.search(q, allowed_docs=others)
    assert len(hits) == assistant.s.top_k
    assert all(h.chunk.doc_name != "Refund_Policy_2026.pdf" for h in hits)


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_access_filter_in_every_retrieval_mode(assistant, mode):
    allowed = {"shipping_faq.html"}
    for q in ACL_QUESTIONS:
        hits = retrieve(assistant.index, q, 6, 30, mode=mode, allowed_docs=allowed)
        assert all(h.chunk.doc_name in allowed for h in hits), (mode, q)
        only = assistant.index.chunk_ids_for(allowed)
        assert all(cid in only for cid, _ in assistant.index.vector_search(q, 30, only))
        assert all(cid in only for cid, _ in assistant.index.keyword_search(q, 30, only))


def test_access_filter_with_query_rewrites(assistant, monkeypatch):
    monkeypatch.setattr(assistant.s, "rewrite", True)
    allowed = ["Q3_2026_Board_Memo.pdf"]
    client = RewriteClient("- refund window annual plan\n- Cascade payment terms net days")
    hits = assistant.search("refunds", client=client, allowed_docs=allowed)
    assert client.calls["rewrite"] == 1 and hits
    assert {h.chunk.doc_name for h in hits} == set(allowed)
    multi = retrieve_multi(assistant.index, ["refunds", "Cascade payment terms"], allowed_docs=allowed)
    assert multi and {h.chunk.doc_name for h in multi} == set(allowed)


def test_access_filter_none_is_unchanged(assistant):
    for q in ACL_QUESTIONS:
        assert _snapshot(assistant.search(q, allowed_docs=None)) == _snapshot(assistant.search(q))
        assert _snapshot(retrieve(assistant.index, q, allowed_docs=None)) == _snapshot(retrieve(assistant.index, q))


def test_access_filter_empty_or_unknown_allows_nothing(assistant):
    for allowed in ([], set(), ["No_Such_File.pdf"]):
        assert assistant.search("What is our refund policy?", allowed_docs=allowed) == []
        ans = assistant.ask("What is our refund policy?", client=ExplodingClient(), allowed_docs=allowed)
        assert ans.text == NOT_FOUND and not ans.hits and not ans.citations


def test_access_filter_matches_doc_id_and_refuses_string(assistant):
    chunk = next(c for c in assistant.index.chunks.values() if c.doc_name == "Cascade_Textile_MSA.txt")
    hits = assistant.search("payment terms", allowed_docs=[chunk.doc_id])
    assert hits and {h.chunk.doc_id for h in hits} == {chunk.doc_id}
    with pytest.raises(TypeError):
        assistant.search("payment terms", allowed_docs="Cascade_Textile_MSA.txt")


def test_access_filter_keeps_scores_of_allowed_chunks(assistant):
    only = assistant.index.chunk_ids_for(["Refund_Policy_2026.pdf", "shipping_faq.html"])
    for q in ACL_QUESTIONS:
        n = len(assistant.index.chunks)
        full_kw = dict(assistant.index.keyword_search(q, n))
        full_vec = dict(assistant.index.vector_search(q, n))
        assert all(full_kw[c] == s for c, s in assistant.index.keyword_search(q, n, only))
        assert all(full_vec[c] == s for c, s in assistant.index.vector_search(q, n, only))


def test_access_filter_refuses_ambiguous_file_name(tmp_path):
    for folder, text in (("hr", "The CEO salary review is confidential."), ("legal", "The office party is on Friday.")):
        (tmp_path / "docs" / folder).mkdir(parents=True)
        (tmp_path / "docs" / folder / "notes.txt").write_text(text)
    a = Assistant(Settings(index_dir=tmp_path / "idx", embedder="hash", rerank=False))
    a.ingest(tmp_path / "docs", log=lambda *_: None)
    with pytest.raises(ValueError, match="notes.txt"):
        a.search("CEO salary", allowed_docs=["notes.txt"])
    with pytest.raises(ValueError):
        a.ask("CEO salary", client=ExplodingClient(), allowed_docs=["notes.txt"])
    legal = next(c.doc_id for c in a.index.chunks.values() if "party" in c.text)
    hits = a.search("CEO salary", allowed_docs=[legal])
    assert hits and all("salary" not in h.chunk.text for h in hits)


# --- T17: broken eval items are rejected with the file, line and field ---

_GOOD = '{"question": "What is the fee?", "doc": "fees", "page": 2, "keywords": ["40"]}'


@pytest.mark.parametrize("bad, field", [
    ('{"question": "What is the fee?"}', "doc"),
    ('{"question": "What is the fee?", "doc": ""}', "doc"),
    ('{"question": "What is the fee?", "doc": "fees", "answerable": "false"}', "answerable"),
    ('{"question": "What is the fee?", "doc": "fees", "page": 0}', "page"),
    ('{"question": "What is the fee?", "doc": "fees", "page": true}', "page"),
    ('{"question": "What is the fee?", "doc": "fees", "keywords": "40"}', "keywords"),
    ('{"question": "", "doc": "fees"}', "question"),
    ('["What is the fee?", "fees"]', "line"),
    ('{"question": "What is the fee?", "doc": "fees"', "line"),
])
def test_load_evalset_rejects_broken_item(tmp_path, bad, field):
    from docqa.evaluate import EvalSetError

    f = tmp_path / "set.jsonl"
    f.write_text(f"{_GOOD}\n\n{bad}\n{_GOOD}\n", encoding="utf-8")  # bad item is on line 3
    with pytest.raises(EvalSetError) as e:
        load_evalset(f)
    msg = str(e.value)
    assert "line 3" in msg and f"'{field}'" in msg and str(f) in msg


def test_load_evalset_accepts_unanswerable_without_doc(tmp_path):
    f = tmp_path / "set.jsonl"
    f.write_text(_GOOD + '\n{"question": "Net revenue in Q2?", "answerable": false}\n', encoding="utf-8")
    items = load_evalset(f)
    assert len(items) == 2 and items[1]["answerable"] is False


@pytest.mark.parametrize("name", ["sample.jsonl", "hard.jsonl"])
def test_shipped_evalsets_still_load(name):
    import json

    path = ROOT / "evals" / name
    raw = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert load_evalset(path) == raw


def test_cli_eval_broken_file_exits_2_before_index(tmp_path, monkeypatch, capsys):
    import docqa.cli as cli

    def no_assistant(*a, **k):
        raise AssertionError("Assistant must not be constructed for a broken eval file")

    monkeypatch.setattr(cli, "Assistant", no_assistant)
    monkeypatch.setenv("DOCQA_INDEX_DIR", str(tmp_path / "idx"))
    f = tmp_path / "set.jsonl"
    f.write_text('{"question": "What is the fee?"}\n', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        cli.main(["eval", str(f)])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "line 1" in err and "'doc'" in err
    assert not (tmp_path / "idx").exists()


# ---------- T16: grouped citations "[1, 2]" ----------

@pytest.mark.parametrize("marker", ["[1, 2]", "[1,2]"])
def test_grouped_citation_cites_each_number(marker):
    cites, invalid = parse_citations(f"It is 45 days {marker}.", _hits("45 days.", "Also 45 days."))
    assert [c.n for c in cites] == [1, 2] and invalid == []


def test_grouped_citation_reports_out_of_range_number():
    cites, invalid = parse_citations("It is 45 days [1, 99].", _hits("45 days.", "Other."))
    assert [c.n for c in cites] == [1] and invalid == [99]


def test_grouped_citation_adjacent_markers_unchanged():
    cites, invalid = parse_citations("It is 45 days [1][2].", _hits("45 days.", "Other."))
    assert [c.n for c in cites] == [1, 2] and invalid == []


@pytest.mark.parametrize("marker", ["[2026 edition]", "[1.5]", "[]", "[1,]"])
def test_grouped_citation_rejects_non_markers(marker):
    assert parse_citations(f"See the guide {marker}.", _hits("Guide.", "Other.")) == ([], [])


def test_grouped_citation_numbers_supported_by_any_cited_passage():
    ans = _ask("The fee is $40 [1, 2].", "There is a fee.", "The fee is $40.")
    assert [c.n for c in ans.citations] == [1, 2]
    assert ans.unsupported_numbers == [] and ans.grounded


def test_grouped_citation_unsupported_number_reported():
    ans = _ask("The fee is $40 [1, 2].", "There is a fee.", "The fee is $50.")
    assert ans.unsupported_numbers == ["40"]


def test_grouped_citation_after_period_belongs_to_sentence():
    assert split_sentences("The fee is $40. [1, 2]") == ["The fee is $40. [1, 2]"]
    ans = _ask("The fee is $40. [1, 2]", "There is a fee.", "The fee is $40.")
    assert ans.unsupported_numbers == [] and ans.grounded


def test_grouped_citation_needs_positive_integers():
    assert parse_citations("It costs [1,000] [0, 1].", _hits("Fee.", "Other.")) == ([], [])
    ans = _ask("It costs 1,000 dollars [1,000] [1].", "It costs 1,000 dollars.")
    assert ans.unsupported_numbers == [] and [c.n for c in ans.citations] == [1]
