"""Bootstrap 95% intervals for the retrieval ablation, on an existing index.

Resamples the answerable questions with replacement (seeded, so reruns match) and reports hit@k and MRR
per retriever, plus the paired MRR difference of each retriever against hybrid. A difference whose
interval contains 0 is not evidence of a real gap on this many questions.

Usage (after a normal ingest; set DOCQA_RERANK=1 to include the cross-encoder in every row):
    python scripts/bootstrap_ci.py evals/sample.jsonl [evals/hard.jsonl ...] [--n 10000] [--seed 0]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa.config import Settings  # noqa: E402
from docqa.evaluate import load_evalset, run_eval  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402
from docqa.retrieve import MODES  # noqa: E402


def per_question(rows: list[dict], items: list[dict]) -> list[tuple[float, float]]:
    """(hit, reciprocal rank) for each answerable question."""
    out = []
    for row, item in zip(rows, items):
        if item.get("answerable", True):
            r = row["rank"]
            out.append((1.0 if r else 0.0, 1.0 / r if r else 0.0))
    return out


def bootstrap(values: list[float], n: int, rng: random.Random) -> tuple[float, float, float]:
    """Mean and 95% percentile interval of the mean."""
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(values) / k, means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_diff(a: list[float], b: list[float], n: int, rng: random.Random) -> tuple[float, float, float]:
    return bootstrap([x - y for x, y in zip(a, b)], n, rng)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    a = Assistant(Settings())
    print(f"embedder={a.s.embedder} rerank={a.s.rerank} resamples={args.n} seed={args.seed}")
    for f in args.files:
        items = load_evalset(Path(f))
        pq = {m: per_question(run_eval(a, items, mode=m)["rows"], items) for m in MODES}
        q = len(pq["hybrid"])
        print(f"\n{f}: {q} answerable questions\n")
        print("| retrieval | hit@k [95% CI] | MRR [95% CI] | MRR vs hybrid [95% CI] |\n|---|---|---|---|")
        for m in MODES:
            rng = random.Random(args.seed)
            h = bootstrap([x[0] for x in pq[m]], args.n, rng)
            r = bootstrap([x[1] for x in pq[m]], args.n, rng)
            d = "-" if m == "hybrid" else "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                *paired_diff([x[1] for x in pq[m]], [x[1] for x in pq["hybrid"]], args.n, rng))
            print(f"| {m} | {h[0]:.3f} [{h[1]:.3f}, {h[2]:.3f}] | {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] | {d} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
