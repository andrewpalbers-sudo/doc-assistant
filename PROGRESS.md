# Progress log

Newest last. Each loop run reads the last 3 entries and the Lessons first.

## Lessons
- Eval scores are noisy until T1 lands: compare medians, not single runs.
- The cloud can't download Hugging Face models. Use `DOCQA_EMBEDDER=hash` and `DOCQA_RERANK=0`; real-embedding results are a PC job.

## 2026-12-08 - SETUP - DONE
Repo created from the Dec 7 build. pytest 8/8. Added the eval gate (frozen corpus, median of 3, floor hit@k 0.75 / mrr 0.54), LOOP.md, TASK.md, CI.
Friction: the first gate run showed eval scores change between identical runs; T1 fixes it.
