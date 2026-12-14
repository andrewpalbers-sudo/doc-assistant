# Task backlog

Ordered. One task per run. Each Done check must pass in a cloud run with no API key and no model downloads (use `DOCQA_EMBEDDER=hash`, the fake LLM pattern in tests/).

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

- [ ] **T11 Scoped access for the MCP server and CLI.** T5 added `allowed_docs` to the Python API only. Add `--allow <file name or doc id>` (repeatable) to `python -m docqa mcp`, `ask` and `search`, so a client started with a scope can only search, list and be answered from those documents. Out-of-scope documents are simply absent: `search_documents` and `search` never return their passages, `list_documents` never names them, and `ask` never puts them in the prompt or its citations. With a scope set, each `list_documents` entry also carries its `doc_id`, and `pages` counts that document only. An `--allow` name shared by two documents (same file name in two folders) is refused at startup with exit code 2 and a message that lists every matching doc id with its path, so the user can pass one of those ids instead; it is never guessed. Scoped permissions and input validation on an MCP server are what forward-deployed portfolios are expected to show.
  Done check: tests with the hash embedder and a small synthetic corpus that holds two same-named files in different folders show: (1) with `--allow`, MCP `search_documents` and `list_documents` results and CLI `search` output never include a disallowed document; (2) a fake-client test of `ask --allow` asserts the prompt the fake client receives contains no text from a disallowed document and the printed citations name only allowed documents, while a question whose best passage is in a disallowed document is still answered only from allowed ones; (3) `--allow <shared name>` makes `mcp`, `ask` and `search` exit 2, and the message contains both matching doc ids; (4) `--allow <one of those ids>` starts, `list_documents` lists exactly that document with its `doc_id` and its own page count (not the two files' combined count), and search returns only its passages; (5) without `--allow`, MCP responses and CLI output are byte-identical to main; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+3+3 = 12
  Blocked by: none

- [ ] **T12 Abstain on weak retrieval.** Add an optional confidence floor on the top cosine similarity returned by `Index.vector_search` for the user's question (the raw score, before RRF fusion, which only encodes ranks): with `DOCQA_ABSTAIN_COSINE` set (off by default) and the best cosine below it, `ask` and `eval <file> --answers` return the standard refusal without calling the LLM, and `eval --answers` counts those as refusals. Add `eval <file> --abstain-sweep`, which takes thresholds from the deciles of the observed top-cosine values and reports, per threshold, the share of unanswerable questions refused and the share of answerable ones wrongly refused, so the floor is picked from data. Refusing before the model call saves cost and removes a common source of invented answers; with the hash embedder the numbers only prove the mechanics, and the real threshold is a PC run with the real embedder.
  Done check: fake-client tests show the client is never called when the floor refuses, in both `ask` and `eval --answers`, and is called as before when the floor is unset (answers and hits byte-identical to main); a test on a small synthetic corpus shows an off-topic question's top cosine is below an on-topic one's, so one threshold refuses the first and answers the second; a sweep test with hand-computed values (given top cosines for 2 answerable and 2 unanswerable items and a fixed threshold list, assert each row's two shares exactly); `python -m docqa eval evals/hard.jsonl --abstain-sweep` runs offline after ingesting `evals/fixture_corpus` with `DOCQA_EMBEDDER=hash DOCQA_RERANK=0` and prints at least 3 rows with different refusal shares; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+3+2 = 11
  Blocked by: none

- [ ] **T13 Context precision in evals.** Add a retrieval metric next to hit@k and MRR in `python -m docqa eval`: for each answerable question, the share of the top-k passages that are relevant; report the mean as `context_precision`. A passage is relevant only if it comes from the item's expected document and, when the item names a page, from that page; when the item has keywords, the passage must also contain one of them. Keywords only narrow the match, never widen it, so a keyword found in another document never counts. It needs no LLM, so the gate can compute it for free, and it shows whether the prompt is being filled with noise, which hit@k cannot see. Reported only: `evals/baseline.json` and the gate's pass rule stay unchanged.
  Done check: tests on a small synthetic corpus with hand-computed values: all top-k passages relevant gives 1.0; one relevant passage in six gives 0.167; a passage from a different document that contains the item's keyword does not count; a passage from the expected document but another page does not count; an unanswerable question is excluded from the mean; `hit@k` and `mrr` values from `eval` are identical to main on `evals/sample.jsonl`; `python -m docqa eval evals/hard.jsonl` prints `context_precision` offline after ingesting `evals/fixture_corpus` with `DOCQA_EMBEDDER=hash DOCQA_RERANK=0`; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+3+2 = 11
  Blocked by: none

- [ ] **T14 Prefer the current version of a document.** Off by default (`DOCQA_PREFER_CURRENT=1`): at ingest, tag each document with a version year read from its file name or first page (for example "2023" and "OLD" in a name), and group documents that cover the same subject by a normalized name stem plus a small alias list (config, with a default entry that makes "return policy" and "refund policy" one subject), so Return_Policy_2023_OLD and Refund_Policy_2026 form one group. The member with the latest year and no OLD marker is current; the others are superseded. At search time, passages from a superseded member of a group move below the current member's passages, unless the question names the older year; answers that still cite a superseded document say so. The hard eval set already holds old-versus-current return policy questions to measure it.
  Done check: a test ingests `evals/fixture_corpus` with `DOCQA_EMBEDDER=hash DOCQA_RERANK=0` and asserts that Return_Policy_2023_OLD and Refund_Policy_2026 are in one group with Refund_Policy_2026 current, and that with the flag on, for "Is the return window still 30 days?" every Refund_Policy_2026 hit ranks above every Return_Policy_2023_OLD hit, while for the hard set's question naming the 2023 edition the hits are identical with the flag on and off (no demotion); a test removes the default alias entry and shows the two no longer group; a fake-client test shows an answer citing a superseded document carries the note; with the flag off, hits are byte-identical to main; `python -m docqa eval evals/hard.jsonl` with the flag on and off both run offline (hash embedder) and the PR body reports both rows; `pytest -q` and `python scripts/eval_gate.py` pass.
  Score: 3+3+2+3 = 11
  Blocked by: none
