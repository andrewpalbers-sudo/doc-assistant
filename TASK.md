# Task backlog

Ordered. One task per run. Each Done check must pass in a cloud run with no API key and no model downloads (use `DOCQA_EMBEDDER=hash`, the fake LLM pattern in tests/).

- [ ] **T15 Re-ingest replaces an edited file.** Bug, reproduced on main: ingest `policy.txt` saying "30 days", change it to "45 days", ingest the folder again, and `search` returns both versions under the same file name, so an answer can cite text that no longer exists (doc ids come from the text, and nothing removes the old id). Make `Assistant.ingest` remove the chunks of the earlier version from both the vector and keyword indexes when the same source file is ingested with different text. Identify the source by its resolved path stored with the document, so two same-named files in different folders both stay. Two such files with identical text share one doc id, so record every path that holds a document (also when ingest skips the file as already indexed) and remove an old id's chunks only when no other recorded path still has that content. Documents from an index built before this change have no stored path, and a re-ingest does not give them one, so an edit never removes them (`--reset` rebuilds). Deleted files are out of scope: a deleted file's recorded path still counts.
  Done check: new tests with the hash embedder and a temp index pass; (1), (2) and (6) fail on main, while (3), (4), (5), (7) and (8) guard against deleting too much (their search assertions already hold on main): (1) after the edit and re-ingest, `vector_search` and `keyword_search` return no chunk containing "30 days", `search` returns the "45 days" text, and the index holds one doc id for the file; (2) the same holds after reopening the index in a new `Assistant`; (3) re-ingesting with no change reports the file as skipped and leaves chunk ids identical; (4) `a/policy.txt` and `b/policy.txt` with different text both remain, and editing one leaves the other's chunk ids identical; (5) if loading the edited file raises, the old chunks are still there; (6) `a/policy.txt` and `b/policy.txt` start with identical "30 days" text: after editing only `a`, re-ingesting and reopening the index, "30 days" is still returned by `vector_search` and `keyword_search` and the paths recorded for its doc id are exactly `b/policy.txt`; after `b` is edited too and re-ingested, no chunk contains "30 days"; (7) when `a` and `b` swap their texts between two ingests, both texts are still searchable and each path is recorded under its new doc id; (8) in an index holding a document with no recorded path, re-ingesting the file unchanged and then edited leaves the old chunks in place; `pytest -q` and `python scripts/eval_gate.py` pass with `DOCQA_EMBEDDER=hash DOCQA_RERANK=0`.
  Score: 3+3+2+3 = 11
  Blocked by: none

- [ ] **T16 Read grouped citations.** Bug, reproduced on main: `parse_citations("It is 45 days [1, 2].", hits)` returns no citations and no invalid numbers, so a correctly cited answer is marked not grounded and its figures are flagged unsupported, and `[1, 99]` hides a citation to a source that does not exist. Parse a bracket holding only positive integers separated by commas (optional spaces) as one citation per number, in both `docqa/answer.py` and the per-sentence citation lookup in `docqa/grounding.py`, through one shared helper.
  Done check: new tests: `[1, 2]` and `[1,2]` each give citations 1 and 2; `[1, 99]` with two hits gives citation 1 and invalid `[99]`; `[1][2]` is unchanged; `[2026 edition]`, `[1.5]`, `[]` and `[1,]` give neither citations nor invalid numbers; a fake-client answer "The fee is $40 [1, 2]." where only passage 2 contains 40 is grounded with `unsupported_numbers == []`, and the same answer where neither passage contains 40 reports it; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+3+2 = 11
  Blocked by: none

- [ ] **T17 Reject broken eval items.** Bug, reproduced on main: an eval item with no `doc` key counts as a hit on any non-empty result, because `""` is a substring of every file name, so one typo can report hit@k 1.0. Validate items in `load_evalset`: `question` is a non-empty string, `answerable` is a JSON boolean when present, an answerable item has a non-empty string `doc`, `page` is a positive integer when present, `keywords` is a list of non-empty strings when present. Raise one error naming the file, the 1-based line number and the field; `python -m docqa eval` prints it and exits 2 before opening the index or calling a model.
  Done check: new parametrized tests cover each rule failing (missing doc, doc `""`, `"answerable": "false"`, page `0`, page `true`, keywords as a string, empty question, a line that is not a JSON object) and assert the message contains the line number and field; an unanswerable item with no `doc` loads; `evals/sample.jsonl` and `evals/hard.jsonl` load unmodified with the same item counts as main; a CLI test asserts exit code 2 and that `Assistant` is never constructed; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+3+2 = 11
  Blocked by: none

- [ ] **T18 Compare two eval runs.** `eval --out` writes per-question results, but seeing what a change broke means reading two JSON files by hand, and an unchanged average can hide one question fixed and another broken. Add `python -m docqa compare before.json after.json`: match rows by question and list each as fixed (miss to hit), broken (hit to miss), moved (hit in both, rank changed, with both ranks) or unchanged, plus the hit@k and MRR deltas. Each delta is the after file's `summary` value minus the before file's, rounded to 3 decimals and printed with its sign (`n/a` if either is null). Unanswerable questions are excluded from both denominators, as `run_eval` already does when it writes the summary; do not recompute the metrics from the rows, where an unanswerable question and a miss both have rank null. A row with rank null in both files counts as unchanged. Exit 1 if anything is broken, 0 otherwise, 2 if a file is unreadable, lacks `rows` or `summary` (as `--ablate --out` files do), has duplicate questions or the two files hold different question sets. Reads only the two files: no index, no model.
  Done check: tests with hand-written result files: one fixed plus one broken with identical hit@k in both files still exits 1 and names the broken question; rank 3 to 1 is reported as moved with both ranks and exits 0; identical files exit 0 with every row unchanged; exact deltas on unequal files with five answerable questions (the fifth missed in both) and one unanswerable: ranks 1, 3, null, 2, null and null (summary hit@k 0.6, mrr 0.367) against 1, 1, 2, 2, null and null (0.8, 0.6) print hit@k `+0.200` and MRR `+0.233` and exit 0 (dividing by all six rows would give `+0.167` and `+0.194`; dropping both null rows would give `+0.250` and `+0.292`), and the same two files in reverse order print `-0.200` and `-0.233` and exit 1; a duplicate question, a question present in only one file, an `--ablate` output file and invalid JSON each exit 2; the command runs with `DOCQA_INDEX_DIR` pointing at a path that does not exist and does not create it; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+3+2 = 11
  Blocked by: none

- [x] (PR #1) **T1 Repeatable evals.** Eval scores vary run to run on identical input (Chroma's index build, plus doc ids that change when the corpus is regenerated, since PDF and DOCX files carry timestamps). Make ranking deterministic: stable tie-breaks in fusion and search, and doc ids from content that ignores file timestamps. You may set `evals/baseline.json` to the new exact scores, only if they are no lower than the current floor.
  Done check: `python scripts/eval_gate.py` run 5 times prints identical `runs` values every time; then `RUNS = 1` in the gate.
  Score: 3+3+3+2 = 11
  Blocked by: none

- [x] (PR #2) **T2 Faithfulness judge.** Add `python -m docqa eval <file> --answers --judge`: a second LLM call grades each answer as SUPPORTED / PARTIAL / UNSUPPORTED against its cited passages; report the share SUPPORTED.
  Done check: new tests with a fake client cover all three verdicts and a malformed judge reply; existing CLI behavior without `--judge` is unchanged.
  Score: 3+3+3+3 = 12
  Blocked by: T1

- [x] (PR #3) **T3 Query rewriting.** For vague or very short questions, rewrite into 2–3 search queries with the LLM, retrieve for each, and fuse with RRF. Off by default (`DOCQA_REWRITE=1`).
  Done check: tests with a fake client show rewritten queries are fused and that the flag off leaves retrieval byte-identical; eval gate passes.
  Score: 3+3+3+2 = 11
  Blocked by: T1

- [x] (PR #4) **T4 Tables in Word files.** `docx` tables are read as one row per line, cells separated by ` | `, kept on their page.
  Done check: a test builds a .docx with a 3x3 table and asserts each row appears as one line in one chunk; eval gate passes.
  Score: 3+3+3+2 = 11
  Blocked by: T1

- [x] (PR #12) **T5 Per-document access control.** `Assistant.ask(question, allowed_docs=[...])` searches only those documents (vector and keyword).
  Done check: a test proves a passage from a disallowed document never appears in hits or citations; eval gate passes with no filter.
  Score: 3+3+3+3 = 12
  Blocked by: T1

- [x] (PR #14) **T6 README refresh.** Document the new flags, the eval gate, and the loop, and keep the real-embedding results row marked "run on PC".
  Also document: old indexes must be rebuilt with `--reset` (doc-id scheme changed in T1), and re-ingest now parses each file before skipping it.
  Done check: every command in the README runs in the cloud with the hash embedder, or is marked PC-only.
  Score: 3+3+3+2 = 11
  Blocked by: T2, T3, T4, T5

- [x] (PR #8) **T7 MCP server for search.** Add `python -m docqa mcp`: a stdio JSON-RPC server (Model Context Protocol) exposing two tools, `search_documents(query, k)` returning passages with file and page, and `list_documents()`. Validate inputs (empty query, k outside 1-20, wrong types) and return MCP error results instead of crashing; tool descriptions say what each returns. Lets any MCP client use the index with page citations, and is the MCP piece forward-deployed portfolios are expected to show.
  Done check: new tests (hash embedder, temp index from a small synthetic corpus) send `initialize`, `tools/list` and `tools/call` messages to the server's handler function and assert both tools are listed with input schemas, a search returns the expected file and page, and each invalid input returns an error result; `pytest -q` and `python scripts/eval_gate.py` pass. No network, no API key.
  Score: 3+3+2+3 = 11
  Blocked by: none

- [x] (PR #9) **T8 Retrieval ablation table.** Add `python -m docqa eval <file> --ablate`: runs retrieval metrics for vector-only, keyword-only and hybrid (RRF) on the same index and prints a Markdown table of hit@k and MRR per configuration, so the README can show what each component adds. Default `eval` output and hybrid retrieval stay byte-identical.
  Done check: a test on a small synthetic corpus shows a question only BM25 finds (exact code like a section number) and one only the vector side finds, so the three rows differ; plain `eval` output is identical before and after; `pytest -q` and `python scripts/eval_gate.py` pass with `DOCQA_EMBEDDER=hash DOCQA_RERANK=0`.
  Score: 3+3+3+2 = 11
  Blocked by: none

- [x] (PR #7) **T9 Numeric grounding check.** After an answer is generated, check every number in each sentence (amounts, percents, day counts) against the passages that sentence cites; list numbers not found as `unsupported_numbers` on the Answer, warn in `ask`, and report the share of answers with none in `eval --answers`. A cheap deterministic guard against the most damaging RAG error, wrong figures.
  Done check: fake-client tests cover a supported figure, a figure absent from its cited passage, the same figure in another format ("$1,200" in the answer, "1200" in the passage) counting as supported, a refusal, and a sentence citing several passages; existing answer tests unchanged; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+3+3 = 12
  Blocked by: none

- [x] (PR #11) **T10 Hard eval set.** Add `evals/hard.jsonl` (new file; `evals/sample.jsonl` and the baseline stay untouched): at least 12 questions over the frozen fixture corpus aimed at known weak spots: values inside Word tables, the outdated 2023 return policy versus the current one, questions phrased without the document's own words, and 3 unanswerable ones. It is reported, not gated, so later tasks (T3, T8, T9) can show real before/after numbers.
  Done check: a new test loads `evals/hard.jsonl`, asserts at least 12 items with 3 or more unanswerable, and for every answerable item asserts its `doc` matches a fixture file and each keyword appears in the text of the named page as loaded by `docqa.loaders`; `python -m docqa eval evals/hard.jsonl` runs offline after ingesting `evals/fixture_corpus` with the hash embedder; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+3+2 = 11
  Blocked by: none
