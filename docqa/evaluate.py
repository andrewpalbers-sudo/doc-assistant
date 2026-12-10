"""Evals: measure retrieval and answers on a fixed question set, so changes can be compared.

Eval file: JSON lines, one per question:
  {"question": "...", "doc": "refund", "page": 2, "keywords": ["30 days"], "answerable": true}
- doc: substring of the file name the answer lives in (case-insensitive)
- page: optional; if given, a hit must also be on that page
- keywords: optional; strings the answer should contain
- answerable: false for questions the corpus cannot answer (the system should refuse)

Retrieval metrics (free, no LLM):
  hit@k  share of answerable questions whose right passage is in the top k
  MRR    mean of 1/rank of the first right passage (rewards ranking it first)
Ablation (with --ablate, free): hit@k and MRR for vector-only, keyword-only (BM25) and hybrid
  (RRF of both) on the same index, as a Markdown table. Reranker and query rewriting stay off in
  every row so the rows differ only in the retrievers used.
Answer metrics (with --answers, uses the LLM):
  grounded    answer cites only real sources, or correctly refuses
  keyword     answer contains every expected keyword
  refusal     unanswerable questions answered with the refusal sentence
  numbers     share of non-refusal answers whose every number is in a passage its sentence cites
Faithfulness (with --answers --judge, a second LLM call per non-refusal answer):
  supported   share of judged answers the judge marks SUPPORTED against their cited passages
  verdicts    count of each verdict; "invalid" counts judge replies with no clear verdict
"""
from __future__ import annotations

import json
from pathlib import Path

from .answer import NOT_FOUND


def load_evalset(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _is_match(hit, item) -> bool:
    if item.get("doc", "").lower() not in hit.chunk.doc_name.lower():
        return False
    return "page" not in item or hit.chunk.page == item["page"]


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


def run_eval(assistant, items: list[dict], with_answers: bool = False, client=None, judge: bool = False) -> dict:
    rows, hits_at_k, rr = [], [], []
    for item in items:
        answerable = item.get("answerable", True)
        hits = assistant.search(item["question"], client=client)
        rank = next((i for i, h in enumerate(hits, 1) if _is_match(h, item)), None) if answerable else None
        row = {"question": item["question"], "rank": rank}
        if answerable:
            hits_at_k.append(rank is not None)
            rr.append(1.0 / rank if rank else 0.0)
        if with_answers:
            from .answer import answer

            ans = answer(item["question"], hits, assistant.s.llm_model, client=client)
            row["grounded"] = ans.grounded
            row["refused"] = ans.text.strip() == NOT_FOUND
            kws = item.get("keywords", [])
            row["keyword"] = all(k.lower() in ans.text.lower() for k in kws) if answerable else None
            row["answer"] = ans.text
            row["unsupported_numbers"] = ans.unsupported_numbers
            if judge:
                row.update(_judge_row(ans, assistant.s.llm_model, client))
        rows.append(row)

    summary = {
        "questions": len(items),
        "hit@k": round(sum(hits_at_k) / len(hits_at_k), 3) if hits_at_k else None,
        "mrr": round(sum(rr) / len(rr), 3) if rr else None,
    }
    if with_answers:
        ans_rows = [r for r, it in zip(rows, items) if it.get("answerable", True)]
        un_rows = [r for r, it in zip(rows, items) if not it.get("answerable", True)]
        summary["grounded"] = round(sum(r["grounded"] for r in rows) / len(rows), 3)
        summary["keyword"] = round(sum(bool(r["keyword"]) for r in ans_rows) / len(ans_rows), 3) if ans_rows else None
        summary["refusal"] = round(sum(r["refused"] for r in un_rows) / len(un_rows), 3) if un_rows else None
        summary["numbers"] = _numbers_share(rows)
    if with_answers and judge:
        summary.update(_judge_summary(rows))
    return {"summary": summary, "rows": rows}


def _rank(hits, item) -> int | None:
    return next((i for i, h in enumerate(hits, 1) if _is_match(h, item)), None)


def run_ablation(assistant, items: list[dict]) -> list[dict]:
    """Retrieval metrics per retriever configuration over the answerable items."""
    from .retrieve import MODES, retrieve_mode

    answerable = [it for it in items if it.get("answerable", True)]
    rows = []
    for mode in MODES:
        ranks = [_rank(retrieve_mode(assistant.index, it["question"], mode, assistant.s.top_k, assistant.s.candidates), it)
                 for it in answerable]
        n = len(ranks)
        rows.append({
            "config": mode,
            "hit@k": round(sum(r is not None for r in ranks) / n, 3) if n else None,
            "mrr": round(sum(1.0 / r for r in ranks if r) / n, 3) if n else None,
            "ranks": ranks,
        })
    return rows


def ablation_table(rows: list[dict], k: int) -> str:
    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"

    lines = [f"| retrieval | hit@{k} | MRR |", "|---|---|---|"]
    lines += [f"| {r['config']} | {fmt(r['hit@k'])} | {fmt(r['mrr'])} |" for r in rows]
    return "\n".join(lines)
