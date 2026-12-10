# Task backlog

Ordered. One task per run. Each Done check must pass in a cloud run with no API key and no model downloads (use `DOCQA_EMBEDDER=hash`, the fake LLM pattern in tests/).

- [x] (PR pending) **T1 Repeatable evals.** Eval scores vary run to run on identical input (Chroma's index build, plus doc ids that change when the corpus is regenerated, since PDF and DOCX files carry timestamps). Make ranking deterministic: stable tie-breaks in fusion and search, and doc ids from content that ignores file timestamps. You may set `evals/baseline.json` to the new exact scores, only if they are no lower than the current floor.
  Done check: `python scripts/eval_gate.py` run 5 times prints identical `runs` values every time; then `RUNS = 1` in the gate.
  Blocked by: none

- [x] (PR #2) **T2 Faithfulness judge.** Add `python -m docqa eval <file> --answers --judge`: a second LLM call grades each answer as SUPPORTED / PARTIAL / UNSUPPORTED against its cited passages; report the share SUPPORTED.
  Done check: new tests with a fake client cover all three verdicts and a malformed judge reply; existing CLI behavior without `--judge` is unchanged.
  Blocked by: T1

- [ ] **T3 Query rewriting.** For vague or very short questions, rewrite into 2–3 search queries with the LLM, retrieve for each, and fuse with RRF. Off by default (`DOCQA_REWRITE=1`).
  Done check: tests with a fake client show rewritten queries are fused and that the flag off leaves retrieval byte-identical; eval gate passes.
  Blocked by: T1

- [x] (PR #4) **T4 Tables in Word files.** `docx` tables are read as one row per line, cells separated by ` | `, kept on their page.
  Done check: a test builds a .docx with a 3x3 table and asserts each row appears as one line in one chunk; eval gate passes.
  Blocked by: T1

- [ ] **T5 Per-document access control.** `Assistant.ask(question, allowed_docs=[...])` searches only those documents (vector and keyword).
  Done check: a test proves a passage from a disallowed document never appears in hits or citations; eval gate passes with no filter.
  Blocked by: T1

- [ ] **T6 README refresh.** Document the new flags, the eval gate, and the loop, and keep the real-embedding results row marked "run on PC".
  Also document: old indexes must be rebuilt with `--reset` (doc-id scheme changed in T1), and re-ingest now parses each file before skipping it.
  Done check: every command in the README runs in the cloud with the hash embedder, or is marked PC-only.
  Blocked by: T2, T3, T4, T5
