"""Explain each eval miss from an `eval --out` file and the eval set it was run on.

  python -m docqa triage results.json evals/sample.jsonl

Each answerable question, joined to its results row by question text, is one of (first rule wins):
  FOUND_TOP   rank 1
  LOW_RANK    rank 2 or more
  WRONG_PAGE  missed, but a returned hit has the expected doc on another page
  WRONG_DOC   missed, and no returned hit has the expected doc
Unanswerable questions count as SKIPPED. Doc names match as in `evaluate._is_match`: the expected
doc, lowercased, is a substring of the hit's file name. Reads only the two files: no index, no model.
Exit codes: 0 no WRONG_PAGE or WRONG_DOC, 1 at least one, 2 a file is unusable or the two don't join.
"""
from __future__ import annotations

import json
from pathlib import Path

from .evaluate import EvalSetError, load_evalset

CATEGORIES = ("FOUND_TOP", "LOW_RANK", "WRONG_PAGE", "WRONG_DOC", "SKIPPED")
FAILING = ("WRONG_PAGE", "WRONG_DOC")


class TriageError(ValueError):
    """A results or eval file that cannot be triaged; the message says which file and why."""


def _is_rank(value) -> bool:
    return value is None or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)


def _is_hit(hit) -> bool:
    page = hit.get("page") if isinstance(hit, dict) else None
    return isinstance(hit, dict) and isinstance(hit.get("doc"), str) and isinstance(page, int) and not isinstance(page, bool)


def _check_row(path: Path, row) -> None:
    if not isinstance(row, dict) or not isinstance(row.get("question"), str) or "rank" not in row:
        raise TriageError(f"{path}: every row needs `question` and `rank`")
    if "hits" not in row:
        raise TriageError(f"{path}: rows have no `hits`; re-run `python -m docqa eval <evalset> --out <file>` to record them")
    if not _is_rank(row["rank"]):
        raise TriageError(f"{path}: rank must be a positive integer or null: {row['question']}")
    if not isinstance(row["hits"], list) or not all(_is_hit(h) for h in row["hits"]):
        raise TriageError(f"{path}: `hits` must be a list of {{\"doc\": name, \"page\": n}}: {row['question']}")


def load_results(path: Path) -> dict[str, dict]:
    """Read one `eval --out` file and return its rows keyed by question."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise TriageError(f"{path}: cannot read results ({e})") from e
    if isinstance(data, dict) and "ablation" in data:
        raise TriageError(f"{path}: an `--ablate` results file has no per-question rows; use a plain `eval --out` file")
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise TriageError(f"{path}: not an `eval --out` file (needs `rows`)")
    rows: dict[str, dict] = {}
    for row in data["rows"]:
        _check_row(path, row)
        if row["question"] in rows:
            raise TriageError(f"{path}: duplicate question: {row['question']}")
        rows[row["question"]] = row
    return rows


def load_items(path: Path) -> list[dict]:
    """Read and validate the eval set; a duplicate question cannot be joined, so it is an error."""
    try:
        items = load_evalset(Path(path))
    except (OSError, UnicodeDecodeError, EvalSetError) as e:
        raise TriageError(f"{path}: cannot read eval set ({e})") from e
    seen: set[str] = set()
    for item in items:
        if item["question"] in seen:
            raise TriageError(f"{path}: duplicate question: {item['question']}")
        seen.add(item["question"])
    return items


def classify(item: dict, row: dict) -> str:
    """Category of one eval item given its results row."""
    if not item.get("answerable", True):
        return "SKIPPED"
    if row["rank"] == 1:
        return "FOUND_TOP"
    if row["rank"] is not None:
        return "LOW_RANK"
    doc = item["doc"].lower()
    same_doc = [h for h in row["hits"] if doc in h["doc"].lower()]
    if "page" in item and any(h["page"] != item["page"] for h in same_doc):
        return "WRONG_PAGE"
    return "WRONG_DOC"


def triage(rows: dict[str, dict], items: list[dict]) -> dict:
    """Per-item results in eval order, category counts and the number of rows no item claims."""
    missing = [i["question"] for i in items if i["question"] not in rows]
    if missing:
        raise TriageError("eval items with no results row: " + "; ".join(missing))
    results = [{"item": i, "row": rows[i["question"]], "category": classify(i, rows[i["question"]])} for i in items]
    counts = {c: sum(r["category"] == c for r in results) for c in CATEGORIES}
    unmatched = len(set(rows) - {i["question"] for i in items})
    return {"results": results, "counts": counts, "unmatched": unmatched}


def _line(result: dict) -> str:
    item, rank = result["item"], result["row"]["rank"]
    page = f"p.{item['page']}" if "page" in item else "any page"
    shown = "miss" if rank is None else f"#{rank}"
    return f"{result['category']:<10}  rank {shown:<5}  expected {item['doc']} {page}  {item['question']}"


def format_report(result: dict) -> str:
    """One line per answerable item not found at rank 1, then the counts."""
    lines = [_line(r) for r in result["results"] if r["category"] not in ("FOUND_TOP", "SKIPPED")]
    lines += [f"{c}: {n}" for c, n in result["counts"].items()]
    lines.append(f"UNMATCHED_ROWS: {result['unmatched']}")
    return "\n".join(lines)


def run_triage(results_path: str, evalset_path: str) -> tuple[int, str]:
    """Return (exit code, text to print). Raises TriageError for unusable files."""
    result = triage(load_results(Path(results_path)), load_items(Path(evalset_path)))
    failing = any(result["counts"][c] for c in FAILING)
    return (1 if failing else 0), format_report(result)
