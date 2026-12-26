"""Measure retrieval at several chunk sizes: one fresh index per `chunk_words:overlap_words` pair.

  python scripts/chunk_sweep.py --corpus evals/fixture_corpus --evalset evals/sample.jsonl \
      --grid 120:20,220:40,400:60 [--embedder hash] [--out sweep.json]

Each pair is ingested into its own temporary index, the way scripts/eval_gate.py builds one
(no reranker, no query rewriting), and printed as one table row: chunk_words, overlap_words, chunks indexed, hit@k,
MRR and context_precision. `--embedder hash` (the default) is offline; `fastembed` needs the model
download, so run it on a PC. The whole grid, the corpus and the eval set are checked before any
index is built: a bad grid or a missing file exits 2. Nothing is written to data/index.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa.config import Settings  # noqa: E402
from docqa.evaluate import EvalSetError, load_evalset, run_eval  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402

METRICS = ("hit@k", "mrr", "context_precision")


class SweepError(ValueError):
    """A grid or input that cannot be swept; the message says why."""


def _pair(text: str) -> tuple[int, int]:
    parts = text.strip().split(":")
    try:
        if len(parts) != 2:
            raise ValueError
        chunk, overlap = int(parts[0]), int(parts[1])
    except ValueError:
        raise SweepError(f"grid pair {text!r} is not two integers as chunk_words:overlap_words") from None
    if chunk <= 0 or overlap <= 0:
        raise SweepError(f"grid pair {text!r}: both values must be positive")
    if overlap >= chunk:
        raise SweepError(f"grid pair {text!r}: overlap_words must be smaller than chunk_words")
    return chunk, overlap


def parse_grid(text: str) -> list[tuple[int, int]]:
    """`120:20,220:40` -> [(120, 20), (220, 40)]; raises SweepError on any bad or repeated pair."""
    pieces = [p for p in text.split(",") if p.strip()]
    if not pieces:
        raise SweepError("the grid is empty")
    grid: list[tuple[int, int]] = []
    for piece in pieces:
        pair = _pair(piece)
        if pair in grid:
            raise SweepError(f"grid pair {piece.strip()!r} appears twice")
        grid.append(pair)
    return grid


def _load_inputs(corpus: Path, evalset: Path) -> list[dict]:
    if not corpus.is_dir():
        raise SweepError(f"corpus folder not found: {corpus}")
    if not evalset.is_file():
        raise SweepError(f"eval set not found: {evalset}")
    try:
        return load_evalset(evalset)
    except (OSError, UnicodeDecodeError, EvalSetError) as e:
        raise SweepError(f"cannot read eval set ({e})") from e


def sweep_one(corpus: Path, items: list[dict], chunk: int, overlap: int, embedder: str) -> dict:
    """Build a fresh temporary index for one pair and return its table row."""
    with tempfile.TemporaryDirectory() as tmp:
        s = Settings(index_dir=Path(tmp) / "idx", embedder=embedder, rerank=False, rewrite=False,
                     chunk_words=chunk, overlap_words=overlap)
        a = Assistant(s)
        a.ingest(corpus, log=lambda *_: None)
        summary = run_eval(a, items)["summary"]
        row = {"chunk_words": chunk, "overlap_words": overlap, "chunks": len(a.index.chunks)}
    row.update({m: summary[m] for m in METRICS})
    return row


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_table(rows: list[dict]) -> str:
    lines = ["| chunk_words | overlap_words | chunks | hit@k | mrr | context_precision |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['chunk_words']} | {r['overlap_words']} | {r['chunks']} | "
              + " | ".join(_fmt(r[m]) for m in METRICS) + " |" for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="chunk_sweep", description=__doc__.split("\n")[0])
    p.add_argument("--corpus", required=True, type=Path)
    p.add_argument("--evalset", required=True, type=Path)
    p.add_argument("--grid", required=True, help="comma-separated chunk_words:overlap_words pairs")
    p.add_argument("--embedder", default="hash", choices=("hash", "fastembed"))
    p.add_argument("--out", type=Path, help="write the rows as a JSON list, in grid order")
    args = p.parse_args(argv)
    try:
        grid = parse_grid(args.grid)
        items = _load_inputs(args.corpus, args.evalset)
        if args.out and not args.out.parent.is_dir():
            raise SweepError(f"--out folder not found: {args.out.parent}")
    except SweepError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    rows = [sweep_one(args.corpus, items, c, o, args.embedder) for c, o in grid]
    print(format_table(rows))
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
