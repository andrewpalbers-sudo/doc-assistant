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
