# Progress log

Newest last. Each loop run reads the last 3 entries and the Lessons first.

## Lessons
- Evals are exact since T1: any score change is real. Check new test names for collisions with existing ones (a duplicate name silently hides the older test).
- The cloud can't download Hugging Face models. Use `DOCQA_EMBEDDER=hash` and `DOCQA_RERANK=0`; real-embedding results are a PC job.

## 2026-12-08 - SETUP - DONE
Repo created from the Dec 7 build. pytest 8/8. Added the eval gate (frozen corpus, median of 3, floor hit@k 0.75 / mrr 0.54), LOOP.md, TASK.md, CI.
Friction: the first gate run showed eval scores change between identical runs; T1 fixes it.

## 2026-12-08 - T1 - DONE (supervised first run)
PR: see branch loop/T1-repeatable-evals | Cycles: 4 | Checks: pytest 13/13, eval hit@k 0.938 / mrr 0.815 (was a noisy ~0.81 / ~0.60), gate identical across 15+ runs | Reviewer: NOT APPROVED, then APPROVED after fixes
Cause: Chroma's approximate index rebuilt differently each run, plus doc ids from file bytes (PDF/DOCX timestamps). Fix: exact cosine search, stable tie-breaks, ids from file name + text, old indexes need --reset.
Friction: reviewer caught that ingest's skip check still used the old id scheme; a new test shadowed an existing one with the same name.
Lesson: the fresh-context review earns its cost; always run it.

## 2026-12-08 - T2 - DONE
PR: #2 | Cycles: 4 | Checks: pytest 30/30, eval hit@k 0.938 / mrr 0.815, done-check pass (fake-client tests for all 3 verdicts + 7 malformed replies; plain `eval` output byte-identical before/after) | Reviewer: NOT APPROVED, then APPROVED after fixes
Friction: the first verdict parser matched verdict words anywhere, so "VERDICT: NOT SUPPORTED" scored as SUPPORTED; the reviewer caught it. The add_repo tool was not in this session, but the repo was already cloned and pushing worked. The judge has never been run against the real API (no key in the cloud).
Lesson: when parsing LLM output into a metric, require the exact format and treat everything else as invalid, so a parse error can only lower the score; test with negations ("NOT X").

## 2026-12-10 - T4 - DONE
PR: #4 | Cycles: 5 | Checks: pytest 34/34, eval hit@k 0.938 / mrr 0.815 (unchanged), done-check pass (3x3 table rows are lines in one chunk, plus document order, merged cells, long tables) | Reviewer: APPROVED, then APPROVED again after fixing its findings
Friction: T3 was skipped because it already has an open PR (#3). The add_repo tool was not in this session again, but the repo was already cloned and pushing worked. The Done-check test also passes on the old code, because the old loader already used ' | ' per row. The real bug was that tables were moved to the end of the document (wrong page). The first reviewer caught the chunk overlap splicing table rows into one line.
Lesson: before writing the Done-check test, run it against the old code; if it already passes, find the actual gap and test that too.
