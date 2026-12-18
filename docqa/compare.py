"""Compare two `eval --out` result files question by question.

  python -m docqa compare before.json after.json

Each question is fixed (miss to hit), broken (hit to miss), moved (hit in both, rank changed)
or unchanged. Deltas are after minus before, taken from each file's own `summary`, which already
leaves unanswerable questions out of both metrics. Reads only the two files: no index, no model.
Exit codes: 0 nothing broken, 1 something broken, 2 a file is unusable or the question sets differ.
"""
from __future__ import annotations

import json
from pathlib import Path

METRICS = ("hit@k", "mrr")


class CompareError(ValueError):
    """A results file that cannot be compared; the message says which file and why."""


def load_run(path: Path) -> dict:
    """Read one `eval --out` file and return {"summary": ..., "rows": {question: rank}}."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CompareError(f"{path}: cannot read results ({e})") from e
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list) or not isinstance(data.get("summary"), dict):
        raise CompareError(f"{path}: not an `eval --out` file (needs `rows` and `summary`)")
    ranks: dict[str, int | None] = {}
    for row in data["rows"]:
        if not isinstance(row, dict) or not isinstance(row.get("question"), str) or "rank" not in row:
            raise CompareError(f"{path}: every row needs `question` and `rank`")
        if row["question"] in ranks:
            raise CompareError(f"{path}: duplicate question: {row['question']}")
        ranks[row["question"]] = row["rank"]
    return {"summary": data["summary"], "rows": ranks}


def classify(before: int | None, after: int | None) -> str:
    """Status of one question given its rank in each run (None means a miss or unanswerable)."""
    if before is None and after is not None:
        return "fixed"
    if before is not None and after is None:
        return "broken"
    if before is not None and after is not None and before != after:
        return "moved"
    return "unchanged"


def delta(before: dict, after: dict, metric: str) -> str:
    """After minus before for one summary metric, signed to 3 decimals, or n/a if either is null."""
    b, a = before.get(metric), after.get(metric)
    if b is None or a is None:
        return "n/a"
    return f"{round(a - b, 3) + 0.0:+.3f}"  # + 0.0 turns a rounded -0.0 into +0.000


def compare(before: dict, after: dict, before_name: str = "before", after_name: str = "after") -> dict:
    """Row statuses in the before file's order, plus summary deltas."""
    only_before = sorted(set(before["rows"]) - set(after["rows"]))
    only_after = sorted(set(after["rows"]) - set(before["rows"]))
    if only_before or only_after:
        missing = [f"only in {before_name}: {q}" for q in only_before] + [f"only in {after_name}: {q}" for q in only_after]
        raise CompareError("the two files hold different questions; " + "; ".join(missing))
    rows = [
        {"question": q, "status": classify(b, after["rows"][q]), "before": b, "after": after["rows"][q]}
        for q, b in before["rows"].items()
    ]
    deltas = {m: delta(before["summary"], after["summary"], m) for m in METRICS}
    return {"rows": rows, "deltas": deltas}


def _rank(r: int | None) -> str:
    return "miss" if r is None else f"#{r}"


def format_report(result: dict) -> str:
    """Plain-text report: one line per question, then the deltas."""
    lines = []
    for r in result["rows"]:
        detail = "" if r["status"] == "unchanged" else f"  ({_rank(r['before'])} -> {_rank(r['after'])})"
        lines.append(f"{r['status']:<9}  {r['question']}{detail}")
    counts = {s: sum(r["status"] == s for r in result["rows"]) for s in ("fixed", "broken", "moved", "unchanged")}
    lines.append(", ".join(f"{n} {s}" for s, n in counts.items()))
    lines += [f"{m} {result['deltas'][m]}" for m in METRICS]
    return "\n".join(lines)


def run_compare(before_path: str, after_path: str) -> tuple[int, str]:
    """Return (exit code, text to print). Raises CompareError for an unusable pair of files."""
    result = compare(load_run(Path(before_path)), load_run(Path(after_path)), before_path, after_path)
    broken = any(r["status"] == "broken" for r in result["rows"])
    return (1 if broken else 0), format_report(result)
