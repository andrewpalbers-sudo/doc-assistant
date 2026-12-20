"""T20: the MCP server's get_page tool returns every stored passage of one page of one file."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa.config import Settings  # noqa: E402
from docqa.mcp_server import TOOLS, MCPServer  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402

# The two tool definitions as main had them before T20 (json.dumps(TOOLS, sort_keys=True) on main).
MAIN_TOOLS = (
    '[{"description": "Search the indexed documents (hybrid vector + keyword retrieval). Returns up to k passages, '
    'best first, each as {rank, file, page, text, score}. Cite answers as file + page.", "inputSchema": '
    '{"additionalProperties": false, "properties": {"k": {"default": 6, "description": "How many passages to return.", '
    '"maximum": 20, "minimum": 1, "type": "integer"}, "query": {"description": "What to look for, in plain words.", '
    '"minLength": 1, "type": "string"}}, "required": ["query"], "type": "object"}, "name": "search_documents"}, '
    '{"description": "List every indexed document. Returns {documents: [{file, pages}], count} sorted by file name.", '
    '"inputSchema": {"additionalProperties": false, "properties": {}, "type": "object"}, "name": "list_documents"}]'
)

# Six ~45-word paragraphs (~270 words, under one pseudo-page): chunking at 220 words gives page 1 two chunks.
A_PARAS = [
    f"Clause {i}. The landlord inspects unit alpha{i} each spring, records the condition of floors, "
    f"walls and fixtures, and sends the tenant a written summary within ten days. Any repair the "
    f"inspection finds is scheduled with a licensed vendor and logged against unit alpha{i}."
    for i in range(1, 7)
]
B_TEXT = "Bravo storage lockers are assigned by lottery each March and cost 15 dollars a month."
POLICY_TEXT = "Policy: quiet hours run from 10 pm to 7 am every day."


class _NoEmbed:
    """An embedder that fails the test if anything tries to embed."""

    def __getattr__(self, name):
        raise AssertionError(f"get_page must not touch the embedder (called {name})")


def _assistant(index_dir: Path) -> Assistant:
    return Assistant(Settings(index_dir=index_dir, embedder="hash", rerank=False))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    corpus = tmp_path_factory.mktemp("gp_corpus")
    _write(corpus / "a.txt", "\n\n".join(A_PARAS))
    _write(corpus / "b.txt", B_TEXT)
    _write(corpus / "policy.txt", POLICY_TEXT)
    a = _assistant(tmp_path_factory.mktemp("gp_idx"))
    assert a.ingest(corpus, log=lambda *_: None)["failed"] == 0
    return MCPServer(a)


def _call(srv: MCPServer, name: str, arguments) -> dict:
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    return srv.handle(msg)["result"]


def _ok(res: dict) -> dict:
    assert res["isError"] is False, res
    assert json.loads(res["content"][0]["text"]) == res["structuredContent"]
    return res["structuredContent"]


def _err(res: dict) -> str:
    assert res["isError"] is True and "structuredContent" not in res, res
    return res["content"][0]["text"]


def test_page_with_two_chunks_returns_both_in_index_order(server):
    out = _ok(_call(server, "get_page", {"file": "a.txt", "page": 1}))
    stored = [c.text for c in server.assistant.index.chunks.values() if c.doc_name == "a.txt" and c.page == 1]
    assert len(stored) == 2
    assert out == {"file": "a.txt", "page": 1, "passages": stored, "count": 2}
    assert out["passages"][0].startswith("Clause 1.") and "alpha6" in out["passages"][1]


def test_page_never_mixes_files(server):
    out = _ok(_call(server, "get_page", {"file": "a.txt", "page": 1}))
    assert not any("Bravo" in p or "quiet hours" in p for p in out["passages"])
    b = _ok(_call(server, "get_page", {"file": "b.txt", "page": 1}))
    assert b == {"file": "b.txt", "page": 1, "passages": [B_TEXT], "count": 1}


@pytest.mark.parametrize("arguments, message", [
    ({"file": "a.txt", "page": 99}, "no passages on page 99"),
    ({"file": "policy", "page": 1}, "no document named 'policy'"),
    ({"file": "Policy.txt", "page": 1}, "no document named 'Policy.txt'"),
    ({"file": "a.txt", "page": True}, "page must be an integer"),
    ({"file": "a.txt", "page": 0}, "page must be 1 or more"),
    ({"file": "a.txt", "page": "1"}, "page must be an integer"),
    ({"file": "a.txt", "page": 1.5}, "page must be an integer"),
    ({"file": "a.txt", "page": -1}, "page must be 1 or more"),
    ({"file": "a.txt"}, "page is required"),
    ({"page": 1}, "file must be a string"),
    ({"file": "", "page": 1}, "file must not be empty"),
    ({"file": 7, "page": 1}, "file must be a string"),
    ({"file": "a.txt", "page": 1, "extra": 1}, "unknown argument"),
])
def test_bad_input_is_error_result(server, arguments, message):
    assert message in _err(_call(server, "get_page", arguments))


def test_float_page_that_is_whole_works(server):
    out = _ok(_call(server, "get_page", {"file": "policy.txt", "page": 1.0}))
    assert out["page"] == 1 and out["passages"] == [POLICY_TEXT]
    assert isinstance(out["page"], int) and not isinstance(out["page"], bool)


def test_page_two_float_is_accepted(tmp_path):
    from reportlab.pdfgen import canvas

    corpus = tmp_path / "docs"
    corpus.mkdir()
    c = canvas.Canvas(str(corpus / "lease.pdf"))
    for text in ("Page one: rent is due on the first.", "Page two: the pet deposit is 400 dollars."):
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    a = _assistant(tmp_path / "idx")
    assert a.ingest(corpus, log=lambda *_: None)["failed"] == 0
    out = _ok(_call(MCPServer(a), "get_page", {"file": "lease.pdf", "page": 2.0}))
    assert out["page"] == 2 and out["count"] == 1 and "400 dollars" in out["passages"][0]
    assert "rent is due" not in out["passages"][0]


def test_same_name_in_two_folders_is_ambiguous(tmp_path):
    corpus = tmp_path / "docs"
    _write(corpus / "east" / "policy.txt", "East building: trash goes out on Mondays.")
    _write(corpus / "west" / "policy.txt", "West building: trash goes out on Thursdays.")
    a = _assistant(tmp_path / "idx")
    assert a.ingest(corpus, log=lambda *_: None)["failed"] == 0
    assert len({c.doc_id for c in a.index.chunks.values() if c.doc_name == "policy.txt"}) == 2
    text = _err(_call(MCPServer(a), "get_page", {"file": "policy.txt", "page": 1}))
    assert "several" in text and "Mondays" not in text and "Thursdays" not in text


def test_get_page_never_embeds_or_searches(tmp_path):
    corpus = tmp_path / "docs"
    _write(corpus / "policy.txt", POLICY_TEXT)
    a = _assistant(tmp_path / "idx")
    assert a.ingest(corpus, log=lambda *_: None)["failed"] == 0
    a.index.embedder = _NoEmbed()

    def _no_search(*_args, **_kwargs):
        raise AssertionError("get_page must not search")

    a.search = _no_search
    a.index.vector_search = _no_search
    a.index.keyword_search = _no_search
    out = _ok(_call(MCPServer(a), "get_page", {"file": "policy.txt", "page": 1}))
    assert out["passages"] == [POLICY_TEXT]
    # the stub really is armed: search would have failed
    msg = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
           "params": {"name": "search_documents", "arguments": {"query": "quiet hours"}}}
    assert MCPServer(a).handle(msg)["error"]["code"] == -32603


def test_tools_list_has_three_and_old_two_unchanged(server):
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    tools = server.handle(msg)["result"]["tools"]
    assert [t["name"] for t in tools] == ["search_documents", "list_documents", "get_page"]
    assert json.dumps(tools[:2], sort_keys=True) == MAIN_TOOLS
    assert json.dumps(TOOLS[:2], sort_keys=True) == MAIN_TOOLS
    gp = tools[2]
    assert gp["inputSchema"]["required"] == ["file", "page"] and gp["inputSchema"]["additionalProperties"] is False
    assert gp["inputSchema"]["properties"]["page"]["minimum"] == 1 and "Returns" in gp["description"]


def test_existing_tools_results_unchanged(server):
    a = server.assistant
    res = _ok(_call(server, "search_documents", {"query": "storage lockers lottery", "k": 3}))
    expected = [
        {"rank": i, "file": h.chunk.doc_name, "page": h.chunk.page, "text": h.chunk.text, "score": round(h.score, 6)}
        for i, h in enumerate(a.search("storage lockers lottery", 3), 1)
    ]
    assert res == {"query": "storage lockers lottery", "passages": expected}
    assert res["passages"][0]["file"] == "b.txt"
    listed = _ok(_call(server, "list_documents", {}))
    assert listed == {"documents": [{"file": "a.txt", "pages": 1}, {"file": "b.txt", "pages": 1},
                                    {"file": "policy.txt", "pages": 1}], "count": 3}
