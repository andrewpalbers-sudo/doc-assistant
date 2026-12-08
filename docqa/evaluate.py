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
Answer metrics (with --answers, uses the LLM):
  grounded    answer cites only real sources, or correctly refuses
  keyword     answer contains every expected keyword
  refusal     unanswerable questions answered with the refusal sentence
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


def run_eval(assistant, items: list[dict], with_answers: bool = False, client=None) -> dict:
    rows, hits_at_k, rr = [], [], []
    for item in items:
        answerable = item.get("answerable", True)
        hits = assistant.search(item["question"])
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
    return {"summary": summary, "rows": rows}
