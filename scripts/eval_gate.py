"""Retrieval regression gate. Offline: hash embedder, no reranker, no API key.

Ingests the frozen corpus in evals/fixture_corpus (regenerating it changes file
timestamps, hence doc ids and tie order),  runs evals/sample.jsonl and fails (exit 1)
if hit@6 or MRR drops below the baseline in evals/baseline.json.
Usage: python scripts/eval_gate.py [--update-baseline]
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docqa.config import Settings  # noqa: E402
from docqa.evaluate import load_evalset, run_eval  # noqa: E402
from docqa.pipeline import Assistant  # noqa: E402

BASELINE = ROOT / "evals" / "baseline.json"
TOL = 0.0


RUNS = 3  # scores still vary run to run (Chroma index build); TASK.md T1 makes them exact


def one_run() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        a = Assistant(Settings(index_dir=Path(tmp) / "idx", embedder="hash", rerank=False))
        a.ingest(ROOT / "evals" / "fixture_corpus", log=lambda *_: None)
        return run_eval(a, load_evalset(ROOT / "evals" / "sample.jsonl"))["summary"]


def main() -> int:
    runs = [one_run() for _ in range(RUNS)]
    summary = {k: sorted(r[k] for r in runs)[RUNS // 2] for k in ("hit@k", "mrr")}
    summary["runs"] = [[r["hit@k"], r["mrr"]] for r in runs]
    print(json.dumps(summary))
    if "--update-baseline" in sys.argv:
        BASELINE.write_text(json.dumps({"hit@k": summary["hit@k"], "mrr": summary["mrr"]}, indent=2) + "\n")
        print("baseline updated")
        return 0
    base = json.loads(BASELINE.read_text())
    bad = [k for k in ("hit@k", "mrr") if summary[k] < base[k] - TOL]
    if bad:
        print(f"EVAL GATE FAILED: {', '.join(f'{k} {summary[k]} < {base[k]}' for k in bad)}")
        return 1
    print(f"EVAL GATE PASSED (baseline hit@k {base['hit@k']}, mrr {base['mrr']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
