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
