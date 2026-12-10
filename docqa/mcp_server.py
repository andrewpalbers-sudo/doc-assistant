"""MCP server: lets any Model Context Protocol client search the index with page citations.

Transport: JSON-RPC 2.0 over stdio, one message per line (`python -m docqa mcp`). No SDK needed.
Tools:
  search_documents(query, k=6)  passages ranked by hybrid retrieval, each with file, page and text
  list_documents()              every indexed file with its page count
Bad tool input (empty query, k outside 1-20, wrong types, unknown arguments) returns a tool result
with isError true and a message saying what to fix, so the client's model can correct the call.
Protocol errors (unknown method or tool, malformed JSON) return JSON-RPC errors. Nothing crashes
the loop; diagnostics go to stderr because stdout carries the protocol.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Callable, TextIO

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
K_MIN, K_MAX, K_DEFAULT = 1, 20, 6

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_documents",
        "description": (
            "Search the indexed documents (hybrid vector + keyword retrieval). Returns up to k passages, "
            "best first, each as {rank, file, page, text, score}. Cite answers as file + page."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "description": "What to look for, in plain words."},
                "k": {"type": "integer", "minimum": K_MIN, "maximum": K_MAX, "default": K_DEFAULT,
                      "description": "How many passages to return."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_documents",
        "description": "List every indexed document. Returns {documents: [{file, pages}], count} sorted by file name.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


class ToolInputError(ValueError):
    """Bad arguments from the client; reported as an isError tool result."""


def _validate_search(args: dict[str, Any]) -> tuple[str, int]:
    unknown = sorted(set(args) - {"query", "k"})
    if unknown:
        raise ToolInputError(f"unknown argument(s): {', '.join(unknown)}")
    query = args.get("query")
    if not isinstance(query, str):
        raise ToolInputError("query must be a string")
    if not query.strip():
        raise ToolInputError("query must not be empty")
    k = args.get("k", K_DEFAULT)
    if isinstance(k, float) and k.is_integer():
        k = int(k)  # JSON Schema counts 5.0 as an integer
    if isinstance(k, bool) or not isinstance(k, int):
        raise ToolInputError("k must be an integer")
    if not K_MIN <= k <= K_MAX:
        raise ToolInputError(f"k must be between {K_MIN} and {K_MAX}, got {k}")
    return query.strip(), k


def _tool_result(payload: dict[str, Any], is_error: bool = False) -> dict[str, Any]:
    text = payload["error"] if is_error else json.dumps(payload, ensure_ascii=False)
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if not is_error:
        result["structuredContent"] = payload
    return result


class MCPServer:
    def __init__(self, assistant):
        self.assistant = assistant
        self._tools: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "search_documents": self._search,
            "list_documents": self._list,
        }

    def _search(self, args: dict[str, Any]) -> dict[str, Any]:
        query, k = _validate_search(args)
        hits = self.assistant.search(query, k)
        passages = [
            {"rank": i, "file": h.chunk.doc_name, "page": h.chunk.page, "text": h.chunk.text, "score": round(h.score, 6)}
            for i, h in enumerate(hits, 1)
        ]
        return {"query": query, "passages": passages}

    def _list(self, args: dict[str, Any]) -> dict[str, Any]:
        if args:
            raise ToolInputError(f"list_documents takes no arguments, got: {', '.join(sorted(args))}")
        docs = [{"file": name, "pages": pages} for name, pages in sorted(self.assistant.index.documents().items())]
        return {"documents": docs, "count": len(docs)}

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools[params["name"]]
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return _tool_result({"error": "arguments must be an object"}, is_error=True)
        try:
            return _tool_result(tool(args))
        except ToolInputError as e:
            return _tool_result({"error": str(e)}, is_error=True)

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any] | None:
        if method == "initialize":
            return {
                "protocolVersion": _negotiate(params.get("protocolVersion")),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "docqa", "version": "0.1"},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            return self._call_tool(params)
        return None

    def handle(self, message: Any) -> dict[str, Any] | None:
        """Answer one JSON-RPC message. Returns None for notifications (no id)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return _error(message.get("id") if isinstance(message, dict) else None, INVALID_REQUEST, "invalid request")
        msg_id, method = message.get("id"), message["method"]
        if "id" not in message:
            return None  # notification, e.g. notifications/initialized
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _error(msg_id, INVALID_PARAMS, "params must be an object")
        name = params.get("name")
        if method == "tools/call" and not (isinstance(name, str) and name in self._tools):
            return _error(msg_id, INVALID_PARAMS, f"unknown tool: {name!r}")
        try:
            result = self._dispatch(method, params)
        except Exception as e:  # a tool bug must not kill the server
            print(f"docqa mcp: internal error in {method}: {e!r}", file=sys.stderr)
            return _error(msg_id, INTERNAL_ERROR, "internal error")
        if result is None:
            return _error(msg_id, METHOD_NOT_FOUND, f"method not found: {method}")
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _negotiate(requested: Any) -> str:
    """The client's protocol version if we support it, otherwise our latest (the client decides)."""
    return requested if requested in SUPPORTED_VERSIONS else PROTOCOL_VERSION


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _write(stdout: TextIO, reply: dict[str, Any]) -> None:
    stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
    stdout.flush()


def serve(server: MCPServer, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
    """Read one JSON-RPC message per line until EOF; write one response line per request."""
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except (ValueError, RecursionError) as e:  # JSONDecodeError is a ValueError
            _write(stdout, _error(None, PARSE_ERROR, f"parse error: {type(e).__name__}"))
            continue
        try:
            reply = server.handle(message)
        except Exception as e:  # last resort: one bad message must not end the loop
            print(f"docqa mcp: internal error: {e!r}", file=sys.stderr)
            msg_id = message.get("id") if isinstance(message, dict) else None
            reply = _error(msg_id if isinstance(msg_id, (str, int)) else None, INTERNAL_ERROR, "internal error")
        if reply is not None:
            _write(stdout, reply)
