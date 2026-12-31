"""Command line:
  python -m docqa ingest <folder> [--reset | --prune]   (--prune: drop chunks of files deleted from <folder>)
      <folder>/supersedes.json (optional, {"old file name": "new file name"}) marks old sources SUPERSEDED
  python -m docqa ask "What is our refund policy?"
  python -m docqa search "refund policy"          (retrieval only, no API cost unless DOCQA_REWRITE=1)
  python -m docqa eval evals/sample.jsonl [--answers [--judge] [--usage]] [--ablate]
  python -m docqa compare before.json after.json  (diff two `eval --out` files; no index, no model)
  python -m docqa triage results.json evals/sample.jsonl  (why each miss missed; no index, no model)
  python -m docqa docs                            (list indexed documents)
  python -m docqa mcp                             (MCP server on stdio: search_documents, list_documents, get_page)
Set DOCQA_REWRITE=1 to rewrite short questions into 2-3 LLM search queries fused with RRF.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from .config import get_settings
from .pipeline import Assistant

TRUNCATED_NOTE = "(cut off at the token limit; the answer may be incomplete)"


def _print_hits(hits):
    for i, h in enumerate(hits, 1):
        snippet = textwrap.shorten(h.chunk.text.replace("\n", " "), 160)
        print(f"[{i}] {h.chunk.doc_name} p.{h.chunk.page}  (vec #{h.vector_rank}, kw #{h.keyword_rank})\n    {snippet}")


def _print_ablation(a, items, k: int, out: str | None) -> None:
    from .evaluate import ablation_table, run_ablation

    rows = run_ablation(a, items)
    print(ablation_table(rows, k))
    if out:
        Path(out).write_text(json.dumps({"ablation": rows}, indent=2), encoding="utf-8")


def _load_eval_items(file: str) -> list[dict]:
    """Load and validate an eval file before any index or model is touched; exit 2 if it is broken."""
    from .evaluate import EvalSetError, load_evalset

    try:
        return load_evalset(Path(file))
    except EvalSetError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)


def _compare(before: str, after: str) -> int:
    """Run `compare` without touching the index; return the exit code."""
    from .compare import CompareError, run_compare

    try:
        code, report = run_compare(before, after)
    except CompareError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(report)
    return code


def _triage(results: str, evalset: str) -> int:
    """Run `triage` without touching the index; return the exit code."""
    from .triage import TriageError, run_triage

    try:
        code, report = run_triage(results, evalset)
    except TriageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(report)
    return code


def _check_prune(args) -> None:
    """--prune needs an existing folder and no --reset; a mistyped path must never empty the index."""
    if args.reset:
        print("--prune and --reset cannot be combined (--reset already rebuilds the index)", file=sys.stderr)
        sys.exit(2)
    if not Path(args.path).is_dir():
        print(f"--prune needs an existing folder; {args.path!r} is not one", file=sys.stderr)
        sys.exit(2)


def _check_supersedes(path: str) -> None:
    """A malformed supersedes.json exits 2 before the index is opened (or reset) or any document is read."""
    from .superseded import SupersedeError, load_pairs_file

    try:
        load_pairs_file(Path(path))
    except SupersedeError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    p = argparse.ArgumentParser(prog="docqa")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("ingest"); pi.add_argument("path"); pi.add_argument("--reset", action="store_true")
    pi.add_argument("--prune", action="store_true", help="after ingesting, remove files deleted from this folder")
    pa = sub.add_parser("ask"); pa.add_argument("question")
    ps = sub.add_parser("search"); ps.add_argument("query"); ps.add_argument("-k", type=int, default=6)
    pe = sub.add_parser("eval"); pe.add_argument("file"); pe.add_argument("--answers", action="store_true")
    pe.add_argument("--judge", action="store_true", help="with --answers: grade each answer against its cited passages")
    pe.add_argument("--usage", action="store_true",
                    help="with --answers: print answer-call token totals (judge and query-rewrite calls not counted)")
    pe.add_argument("--ablate", action="store_true", help="compare vector-only, keyword-only and hybrid retrieval")
    pe.add_argument("--out", help="write full results JSON here (with --ablate: {\"ablation\": [per-mode summaries]})")
    sub.add_parser("docs")
    sub.add_parser("mcp", help="serve search over the Model Context Protocol (stdio)")
    pc = sub.add_parser("compare", help="list questions fixed, broken or moved between two `eval --out` files")
    pc.add_argument("before"); pc.add_argument("after")
    pt = sub.add_parser("triage", help="classify each eval miss as low rank, wrong page or wrong doc from an `eval --out` file")
    pt.add_argument("results"); pt.add_argument("evalset")
    args = p.parse_args(argv)
    if getattr(args, "judge", False) and not args.answers:
        p.error("--judge needs --answers")
    if getattr(args, "usage", False) and not args.answers:
        p.error("--usage needs --answers")
    if getattr(args, "ablate", False) and args.answers:
        p.error("--ablate measures retrieval only; drop --answers")

    if args.cmd == "compare":
        sys.exit(_compare(args.before, args.after))
    if args.cmd == "triage":
        sys.exit(_triage(args.results, args.evalset))

    if args.cmd == "ingest" and args.prune:
        _check_prune(args)  # before Assistant(): nothing may change on a bad call
    if args.cmd == "ingest":
        _check_supersedes(args.path)
    items = _load_eval_items(args.file) if args.cmd == "eval" else []
    s = get_settings()
    a = Assistant(s, reset=getattr(args, "reset", False))

    if args.cmd == "ingest":
        print(f"Indexing {args.path} with {s.embedder} ...")
        stats = a.ingest(Path(args.path))
        if args.prune:
            stats["pruned"] = a.prune(Path(args.path))
        print(json.dumps(stats))
    elif args.cmd == "mcp":
        from .mcp_server import MCPServer, serve

        serve(MCPServer(a))
    elif args.cmd == "docs":
        for name, pages in sorted(a.index.documents().items()):
            print(f"{name}  ({pages} pages)")
        print(f"{len(a.index.chunks)} chunks total")
    elif args.cmd == "search":
        _print_hits(a.search(args.query, args.k))
    elif args.cmd == "ask":
        ans = a.ask(args.question)
        print("\n" + ans.text + "\n")
        print("Sources:")
        for c in ans.citations:
            print(f"  [{c.n}] {c.doc_name}, page {c.page}: \"{textwrap.shorten(c.passage.replace(chr(10), ' '), 140)}\"")
        if ans.invalid_citations:
            print(f"  WARNING: answer cited sources that do not exist: {ans.invalid_citations}")
        if not ans.grounded:
            print("  WARNING: answer is not grounded in the sources")
        if ans.unsupported_numbers:
            print(f"  WARNING: numbers not found in the passages their sentence cites: {ans.unsupported_numbers}")
        if ans.truncated:
            print(TRUNCATED_NOTE)
    elif args.cmd == "eval":
        from .evaluate import run_eval, usage_line

        if args.ablate:
            _print_ablation(a, items, s.top_k, args.out)
            return
        unanswerable = {i["question"] for i in items if not i.get("answerable", True)}
        answers: list = []
        res = run_eval(a, items, with_answers=args.answers, judge=args.judge, answers=answers)
        for r in res["rows"]:
            mark = "n/a" if r.get("rank") is None and r["question"] in unanswerable else ("MISS" if r["rank"] is None else f"#{r['rank']}")
            verdict = f"  [{r['verdict'] or 'NO VERDICT'}]" if r.get("judged") else ""
            print(f"{mark:>5}  {r['question']}{verdict}")
        print(json.dumps(res["summary"], indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        if args.usage:
            print(usage_line(answers))


if __name__ == "__main__":
    main()
