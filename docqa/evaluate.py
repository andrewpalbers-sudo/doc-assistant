"""Evals: measure retrieval and answers on a fixed question set, so changes can be compared.

Eval file: JSON lines, one per question:
  {"question": "...", "doc": "refund", "page": 2, "keywords": ["30 days"], "answerable": true}
- doc: substring of the file name the answer lives in (case-insensitive)
- page: optional; if given, a hit must also be on that page
- keywords: optional; strings the answer should contain
- answerable: false for questions the corpus cannot answer (the system should refuse)
load_evalset rejects a broken item (EvalSetError naming file, line and field); `eval` exits 2 on one.

Retrieval metrics (free, no LLM):
  hit@k  share of answerable questions whose right passage is in the top k
  MRR    mean of 1/rank of the first right passage (rewards ranking it first)
  context_precision  mean share of returned hits that are a right passage (zero hits count as 0);
         per row as `precision`, null for unanswerable questions and left out of the mean
Each row also records `hits`, the returned hits in rank order as {"doc", "page"}, so
`python -m docqa triage` can explain a miss without re-running retrieval.
Answer metrics (with --answers, uses the LLM):
  grounded    answer cites only real sources, or correctly refuses
  keyword     answer contains every expected keyword
  refusal     unanswerable questions answered with the refusal sentence
  numbers     share of non-refusal answers whose every number is in a passage its sentence cites
  superseded_cited  share of answerable questions whose answer cites a SUPERSEDED file (lower is
              better); per row as `cites_superseded`; null with no answerable questions
Ablation (with --ablate, free): hit@k and MRR for vector-only, keyword-only and hybrid retrieval
on the same index, printed as a Markdown table, to show what each component adds.
Faithfulness (with --answers --judge, a second LLM call per non-refusal answer):
  supported   share of judged answers the judge marks SUPPORTED against their cited passages
  verdicts    count of each verdict; "invalid" counts judge replies with no clear verdict
"""
from __future__ import annotations

import json
from pathlib import Path

from .answer import NOT_FOUND


class EvalSetError(ValueError):
    """An eval file line that breaks the item rules; the message names the file, line and field."""


def _item_problem(item) -> tuple[str, str] | None:
    """Return (field, problem) for the first rule the item breaks, or None if it is valid."""
    if not isinstance(item, dict):
        return "line", "not a JSON object"
    q = item.get("question")
    if not isinstance(q, str) or not q.strip():
        return "question", "must be a non-empty string"
    if "answerable" in item and not isinstance(item["answerable"], bool):
        return "answerable", "must be true or false (a JSON boolean)"
    doc = item.get("doc")
    if item.get("answerable", True) and (not isinstance(doc, str) or not doc.strip()):
        return "doc", "an answerable item needs a non-empty string"
    page = item.get("page")
    if "page" in item and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
        return "page", "must be a positive integer"
    kws = item.get("keywords")
    if "keywords" in item and (not isinstance(kws, list) or not all(isinstance(k, str) and k.strip() for k in kws)):
        return "keywords", "must be a list of non-empty strings"
    return None


def load_evalset(path: Path) -> list[dict]:
    """Read a JSON-lines eval file, raising EvalSetError on the first broken item."""
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            item = None
        problem = _item_problem(item)
        if problem:
            raise EvalSetError(f"{path}, line {n}, field '{problem[0]}': {problem[1]}")
        items.append(item)
    return items


def _is_match(hit, item) -> bool:
    if item.get("doc", "").lower() not in hit.chunk.doc_name.lower():
        return False
    return "page" not in item or hit.chunk.page == item["page"]


def _precision(hits, item) -> float:
    """Share of returned hits that match the item; 0.0 when nothing was returned."""
    return sum(_is_match(h, item) for h in hits) / len(hits) if hits else 0.0


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _judge_row(ans, model: str, client) -> dict:
    from .judge import judge as run_judge

    j = run_judge(ans, model, client=client)
    return {"judged": j.judged, "verdict": j.verdict}


def _judge_summary(rows: list[dict]) -> dict:
    from .judge import VERDICTS

    judged = [r for r in rows if r["judged"]]
    counts = {v: sum(r["verdict"] == v for r in judged) for v in VERDICTS}
    counts["invalid"] = sum(r["verdict"] is None for r in judged)
    share = round(counts["SUPPORTED"] / len(judged), 3) if judged else None
    return {"supported": share, "verdicts": counts}


def _numbers_share(rows: list[dict]) -> float | None:
    claims = [r for r in rows if not r["refused"]]
    return round(sum(not r["unsupported_numbers"] for r in claims) / len(claims), 3) if claims else None


def usage_line(answers: list) -> str:
    """One line totalling answer-call tokens; an answer with no hits made no call and is skipped."""
    calls = [a for a in answers if a.hits]
    counted = [a for a in calls if a.input_tokens is not None]
    return (f"usage: calls={len(calls)} input_tokens={sum(a.input_tokens for a in counted)} "
            f"output_tokens={sum(a.output_tokens for a in counted)} unreported={len(calls) - len(counted)}")


def run_eval(assistant, items: list[dict], with_answers: bool = False, client=None, judge: bool = False,
             mode: str = "hybrid", answers: list | None = None) -> dict:
    """`answers`, if given, collects each Answer (for usage totals) without changing the result."""
    rows, hits_at_k, rr, precisions = [], [], [], []
    for item in items:
        answerable = item.get("answerable", True)
        hits = assistant.search(item["question"], client=client, mode=mode)
        rank = next((i for i, h in enumerate(hits, 1) if _is_match(h, item)), None) if answerable else None
        precision = _precision(hits, item) if answerable else None
        row = {"question": item["question"], "rank": rank, "precision": precision,
               "hits": [{"doc": h.chunk.doc_name, "page": h.chunk.page} for h in hits]}
        if answerable:
            hits_at_k.append(rank is not None)
            rr.append(1.0 / rank if rank else 0.0)
            precisions.append(precision)
        if with_answers:
            from .answer import answer

            ans = answer(item["question"], hits, assistant.s.llm_model, client=client,
                         superseded=getattr(assistant, "superseded", None))
            if answers is not None:
                answers.append(ans)
            row["grounded"] = ans.grounded
            row["refused"] = ans.text.strip() == NOT_FOUND
            kws = item.get("keywords", [])
            row["keyword"] = all(k.lower() in ans.text.lower() for k in kws) if answerable else None
            row["answer"] = ans.text
            row["unsupported_numbers"] = ans.unsupported_numbers
            row["cites_superseded"] = bool(ans.cites_superseded)
            if judge:
                row.update(_judge_row(ans, assistant.s.llm_model, client))
        rows.append(row)

    summary = {
        "questions": len(items),
        "hit@k": round(sum(hits_at_k) / len(hits_at_k), 3) if hits_at_k else None,
        "mrr": round(sum(rr) / len(rr), 3) if rr else None,
        "context_precision": _mean(precisions),
    }
    if with_answers:
        ans_rows = [r for r, it in zip(rows, items) if it.get("answerable", True)]
        un_rows = [r for r, it in zip(rows, items) if not it.get("answerable", True)]
        summary["grounded"] = round(sum(r["grounded"] for r in rows) / len(rows), 3)
        summary["keyword"] = round(sum(bool(r["keyword"]) for r in ans_rows) / len(ans_rows), 3) if ans_rows else None
        summary["refusal"] = round(sum(r["refused"] for r in un_rows) / len(un_rows), 3) if un_rows else None
        summary["numbers"] = _numbers_share(rows)
        summary["superseded_cited"] = _mean([float(r["cites_superseded"]) for r in ans_rows])
    if with_answers and judge:
        summary.update(_judge_summary(rows))
    return {"summary": summary, "rows": rows}


ABLATION_LABELS = {"vector": "vector only", "keyword": "keyword only (BM25)", "hybrid": "hybrid (RRF)"}


def run_ablation(assistant, items: list[dict]) -> list[dict]:
    """Retrieval metrics for each retriever alone and fused, on the same index and questions."""
    from .retrieve import MODES

    return [{"mode": m, **run_eval(assistant, items, mode=m)["summary"]} for m in MODES]


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def ablation_table(rows: list[dict], k: int) -> str:
    """Markdown table of hit@k and MRR per retrieval configuration."""
    lines = [f"| retrieval | hit@{k} | MRR |", "|---|---|---|"]
    lines += [f"| {ABLATION_LABELS[r['mode']]} | {_fmt(r['hit@k'])} | {_fmt(r['mrr'])} |" for r in rows]
    return "\n".join(lines)
