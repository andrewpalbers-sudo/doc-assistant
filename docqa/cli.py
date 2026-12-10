"""Command line:
  python -m docqa ingest <folder> [--reset]
  python -m docqa ask "What is our refund policy?"
  python -m docqa search "refund policy"          (retrieval only, no API cost unless DOCQA_REWRITE=1)
  python -m docqa eval evals/sample.jsonl [--answers [--judge] | --ablate]
  python -m docqa docs                            (list indexed documents)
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


def _print_hits(hits):
    for i, h in enumerate(hits, 1):
        snippet = textwrap.shorten(h.chunk.text.replace("\n", " "), 160)
        print(f"[{i}] {h.chunk.doc_name} p.{h.chunk.page}  (vec #{h.vector_rank}, kw #{h.keyword_rank})\n    {snippet}")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    p = argparse.ArgumentParser(prog="docqa")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("ingest"); pi.add_argument("path"); pi.add_argument("--reset", action="store_true")
    pa = sub.add_parser("ask"); pa.add_argument("question")
    ps = sub.add_parser("search"); ps.add_argument("query"); ps.add_argument("-k", type=int, default=6)
    pe = sub.add_parser("eval"); pe.add_argument("file"); pe.add_argument("--answers", action="store_true")
    pe.add_argument("--judge", action="store_true", help="with --answers: grade each answer against its cited passages")
    pe.add_argument("--ablate", action="store_true", help="retrieval only: hit@k and MRR for vector, keyword and hybrid (reranker and rewriting off in every row)")
    pe.add_argument("--out", help="write full results JSON here")
    sub.add_parser("docs")
    args = p.parse_args(argv)
    if getattr(args, "judge", False) and not args.answers:
        p.error("--judge needs --answers")
    if getattr(args, "ablate", False) and args.answers:
        p.error("--ablate measures retrieval only; drop --answers")

    s = get_settings()
    a = Assistant(s, reset=getattr(args, "reset", False))

    if args.cmd == "ingest":
        print(f"Indexing {args.path} with {s.embedder} ...")
        stats = a.ingest(Path(args.path))
        print(json.dumps(stats))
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
    elif args.cmd == "eval" and args.ablate:
        from .evaluate import ablation_table, load_evalset, run_ablation

        rows = run_ablation(a, load_evalset(Path(args.file)))
        print(ablation_table(rows, s.top_k))
        if args.out:
            Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    elif args.cmd == "eval":
        from .evaluate import load_evalset, run_eval

        items = load_evalset(Path(args.file))
        unanswerable = {i["question"] for i in items if not i.get("answerable", True)}
        res = run_eval(a, items, with_answers=args.answers, judge=args.judge)
        for r in res["rows"]:
            mark = "n/a" if r.get("rank") is None and r["question"] in unanswerable else ("MISS" if r["rank"] is None else f"#{r['rank']}")
            verdict = f"  [{r['verdict'] or 'NO VERDICT'}]" if r.get("judged") else ""
            print(f"{mark:>5}  {r['question']}{verdict}")
        print(json.dumps(res["summary"], indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
