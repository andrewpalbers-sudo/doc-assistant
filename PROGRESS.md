# Progress log

Newest last. Each loop run reads the last 3 entries and the Lessons first.

## Lessons
- Evals are exact since T1: any score change is real. Check new test names for collisions with existing ones (a duplicate name silently hides the older test).
- The cloud can't download Hugging Face models. Use `DOCQA_EMBEDDER=hash` and `DOCQA_RERANK=0`; real-embedding results are a PC job.
- Build PRs never edit TASK.md or PROGRESS.md; the run entry goes in one new file, `progress/<date>-<ID>.md` (Gatekeeper rejected #3 and #4 for this).
- Before writing the Done-check test, run it against the old code; if it already passes, find the real gap and test that too (T4, Gatekeeper note on #4).
- A chunking, overlap or truncation rule that treats one structure specially must handle every paragraph in the chunk, not only the last (Gatekeeper rejection of #4).
- Doc ids hash the file name plus text. A filter or delete keyed on a name or id must be tested with two same-named files in different folders, with identical text shared by two paths, and with a file that moves (T5, T15), and with a name that only contains the old one, such as `xa_old.txt` (T5, T15, T22).
- A PR must not touch a protected path (eval_gate, baseline) even for a one-word safety pin; put the safety in the code's default and note the pin for Andrew (Gatekeeper rejection of #3).
- To prove "unchanged when off", leave the old path untouched and diff exact outputs (hit tuples, stats JSON, tool definitions) against main before and after (T3, T8).
- Test any check over LLM answer text on numbered and bulleted answers, not only prose (T9, T16).
- A task that adds to an exactly pinned set (summary keys, the MCP tool list) must update that test on purpose: record main's output before editing and say in the PR body that the change is intended, so it is not read as editing a test to pass (T19, T20).
- Scout Done checks: when they quote stored numbers, say what the file stores and who writes it; test each new metric or knob by value, not only the headline row; list every exit-2 case (Gatekeeper rejections of scout PRs #28 and #29).
- To prove "byte-identical to main", run one fake-client script on main before editing, record its stdout and `--out` files (golden file), then `cmp` them with the branch's output with the change both off and on (T27, T28).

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

## 2026-12-09 - T3 - DONE
PR: #3 | Cycles: 2 | Checks: pytest 41/41, eval hit@k 0.938 / mrr 0.815, done-check pass (fake-client tests show fusion of rewrites; flag-off hits byte-identical to main over 150 hit lines) | Reviewer: APPROVED
Friction: add_repo was again not in the session, but the repo was already cloned and pushing worked. The rewrite has never been run against the real API, and its effect on real-embedding quality is a PC job. With the flag on, an API error fails the search, and `search` costs API calls for short questions.
Lesson: to prove "unchanged when off", leave the old function untouched, branch around it, and diff a dump of exact hit tuples against main before and after.

## 2026-12-10 - T4 - DONE
PR: #4 | Cycles: 5 | Checks: pytest 34/34, eval hit@k 0.938 / mrr 0.815 (unchanged), done-check pass (3x3 table rows are lines in one chunk; `test_docx_table_keeps_document_order` covers "kept on their page"; merged cells, long tables) | Reviewer: APPROVED, then APPROVED again after fixing its findings
Friction: T3 was skipped because it already has an open PR (#3). The add_repo tool was not in this session, but the repo was already cloned and pushing worked. The Done-check test also passes on the old code, because the old loader already used ' | ' per row; the real bug was that tables were moved to the end of the document (wrong page). The first reviewer caught the chunk overlap splicing table rows into one line.
Lesson: before writing the Done-check test, run it against the old code; if it already passes, find the actual gap and test that too.

## 2026-12-10 - T4 - FIX
PR: #4 | Cycles: 2 | Checks: pytest 36/36, eval hit@k 0.938 / mrr 0.815 (unchanged), new flatten test fails on the old code and passes now, forge_check pass | Reviewer: APPROVED
Fixed Gatekeeper round 1: reverted TASK.md and PROGRESS.md (bookkeeping moved here); `_overlap_tail` now walks every paragraph of the chunk line by line from the end, keeping ` | ` rows whole on their own lines and trimming only prose by words (prose-only tails byte-identical to before; reviewer checked 3000 random cases); a tail-only flag replaces the old final-flush condition, so a whole row longer than the overlap no longer emits a duplicate tail-only chunk.
Friction: add_repo was again missing; forge-lab was cloned read-only over public HTTPS (gh api refuses it in this session), so forge_check ran from that clone. Reviewer note (non-blocking): a prose line containing ' | ' is carried whole rather than word-trimmed; no fixture text has one.
Lesson: an overlap or truncation rule that treats one structure specially must look at every paragraph in the chunk, not only the last one.

## 2026-12-10 - T3 - FIX
PR: #3 | Cycles: 1 | Checks: pytest 41/41, eval hit@k 0.938 / mrr 0.815 with the gate unchanged from main, forge_check pass | Reviewer: APPROVED
Fixed Gatekeeper round 1 by taking its second option: dropped the `rewrite=False` edit to the protected `scripts/eval_gate.py` (rewrite is already off unless DOCQA_REWRITE=1), reverted TASK.md and PROGRESS.md, moved bookkeeping here, merged main.
Friction: the PR still carries the `needs-andrew` label, which only Andrew can clear before the Gatekeeper looks again. If DOCQA_REWRITE=1 is set in the shell, the unpinned gate would try LLM calls; pinning it is Andrew's call on main.
Lesson: a PR must not touch a protected path even for a one-word safety pin; put the safety in the code's default and note the pin for Andrew instead.

## 2026-12-10 - T10 - DONE
PR: (see the [loop] T10 PR) | Cycles: 3 | Checks: pytest 39/39, eval hit@k 0.938 / mrr 0.815 (gate unchanged), done-check pass (20 items, 4 unanswerable; every answerable item names one fixture file, a real page, and keywords found verbatim on that page as loaded by docqa.loaders; `eval evals/hard.jsonl` runs offline), forge_check pass | Reviewer: APPROVED (first pass; reworded "last quarter" to "Q3 2026" after its note)
New `evals/hard.jsonl`, reported, not gated: 3 Word-table values (Handbook p9), 3 old-vs-current return-policy questions (two quote the 2023 figures but expect the 2026 policy, one asks for the 2023 edition on purpose), 10 paraphrased questions, 4 near-miss unanswerables (checked by regex that the corpus has no answer). Hash-embedder baseline: hit@6 0.812, MRR 0.661 (MISS on "monogrammed", "expanding into", "save up vacation").
Friction: second unit of a manually fired daytime run (T8 was first, PR #9). Most fixture text is filler, so facts were found by filtering the filler sentences out first.
Lesson: for an eval set, check that unanswerable questions really have no answer by searching the corpus, not by memory.

## 2026-12-10 - T10 - FIX
PR: #11 | Cycles: 1 | Checks: pytest 80/80, eval hit@k 0.938 / mrr 0.815 (unchanged), `eval evals/hard.jsonl` runs offline, forge_check pass | Reviewer: not re-run (merge only, no new logic)
Merged main into the branch (Builder step 2b: GitHub showed the PR as conflicting after #8 (T7) merged). The only conflict was two test blocks appended at the end of `tests/test_pipeline.py`; kept both, no duplicate test or helper names.
Friction: skipped #9 (T8, CONFLICT verdict) on purpose: it duplicates #10, which already merges cleanly and passed review; reviving #9 would leave two competing T8 PRs. If the Gatekeeper prefers #9, the next run can still merge main into it.
Lesson: none

## 2026-12-10 - T7 - DONE
PR: (see the [loop] T7 PR) | Cycles: 5 | Checks: pytest 55/55, eval hit@k 0.938 / mrr 0.815 (unchanged), done-check pass (initialize, tools/list schemas, search returns Lease_Terms.pdf page 2 and page 3, 10 invalid inputs as isError results, protocol errors, stdio loop, CLI), forge_check pass | Reviewer: NOT APPROVED, then APPROVED after fixes
New `docqa/mcp_server.py`: newline-delimited JSON-RPC 2.0 over stdio with no SDK and no new dependency; `python -m docqa mcp`. Tool-input errors return isError results so the client's model can retry; protocol errors return JSON-RPC errors; nothing ends the loop.
Friction: second task of the run (T9 was first, PR #7); T7, T8 and T10 tied at 11, so the first listed was taken. `serve(stdin=sys.stdin)` bound stdin at import, which the CLI test caught. The reviewer crashed the server with a non-string tool name (unhashable dict lookup outside the try); fixed, and `serve` now catches every per-line failure, including RecursionError from deeply nested JSON. Only tested against the handler and a real stdio pipe, not yet with a real MCP client (Claude Desktop); that is a PC check.
Lesson: a server loop must catch every exception per message, and validate the type of each field before using it as a dict key.

## 2026-12-10 - T7 - FIX
PR: #8 | Cycles: 1 | Checks: pytest 77/77, eval hit@k 0.938 / mrr 0.815 (unchanged), forge_check pass | Reviewer: not re-run (merge only, no new logic)
Merged main into the branch (Builder step 2b: GitHub showed the PR as conflicting, no Gatekeeper verdict yet). Conflicts were two independent additions in `docqa/cli.py` (docstring lines for `mcp` and DOCQA_REWRITE) and `tests/test_pipeline.py` (T7 MCP tests next to T4/T9 tests); kept both, no duplicate test names.
Friction: since T3 merged, `search_documents` goes through `Assistant.search`, so with DOCQA_REWRITE=1 an MCP search makes LLM calls and an API failure returns MCP internal error -32603. Off by default.
Lesson: none

## 2026-12-10 - T8 - DONE
PR: (see the [loop] T8 PR) | Cycles: 4 | Checks: pytest 40/40, eval hit@k 0.938 / mrr 0.815 (unchanged), done-check pass (synthetic corpus: an exact form code only BM25 finds, an all-stopword question only the vector side finds, three different rows; plain `eval` and `search` output byte-identical to main via cmp), forge_check pass | Reviewer: APPROVED (first pass; two style nits applied after)
`retrieve(..., mode=)` with "vector" / "keyword" / "hybrid" (default, code path untouched); `eval --ablate` prints a Markdown table; `--ablate --answers` is refused (retrieval only, no API cost).
Friction: daytime run fired manually; PRs #7 and #8 from the previous run are waiting for the Gatekeeper, and #8's CI was still running. T5 is unscored (pre-dates the Score format), so it was skipped in favour of 11-point tasks. On the fixture corpus with the hash embedder, keyword-only MRR (0.896) beats hybrid (0.815): the toy embedder drags fusion down; real-embedding numbers are a PC job.
Lesson: when a test must show configurations differ, check every pair of rows, not just that one beats another (the first synthetic corpus gave identical vector and keyword rows).

## 2026-12-10 - T9 - DONE
PR: (see the [loop] T9 PR) | Cycles: 4 | Checks: pytest 47/47, eval hit@k 0.938 / mrr 0.815 (unchanged), done-check pass (supported figure, absent figure, "$1,200" vs "1200", refusal, sentence citing several passages; the 10 new answer-level tests fail on the old code), forge_check pass | Reviewer: NOT APPROVED, then APPROVED after fixes
New `docqa/grounding.py`: numbers are compared by value per sentence against only the passages that sentence validly cites; `Answer.unsupported_numbers`, an `ask` warning, and a `numbers` share (non-refusal answers with no unsupported number) in `eval --answers`. Uncited sentences count their numbers as unsupported, matching the prompt's one-citation-per-fact rule.
Friction: open PR #3 (T3) already has a FIXED reply to its only verdict and no conflict, so it was left for the Gatekeeper. The reviewer caught numbered-list markers ("1.", "2.") being flagged as unsupported figures; fixed by stripping list markers and not splitting sentences before a lowercase letter (e.g./i.e.). Known limits, documented in the module: numbers written as words, scaled forms ("$1.2 million"), signs, and "[1, 2]" citation lists.
Lesson: any check over LLM answer text must be tested on list-formatted answers (numbered and bulleted), not only on prose.

## 2026-12-11 - T5 - DONE
PR: (see the [loop] T5 PR) | Cycles: 4 | Checks: pytest 96/96, eval hit@k 0.938 / mrr 0.815 (unchanged), done-check pass (a fake client that cites every source it is shown never cites a disallowed document; 11 new tests, all failing on the old code), forge_check pass | Reviewer: NOT APPROVED, then APPROVED after fix
`allowed_docs` (file names or doc ids) on `Assistant.ask`, `Assistant.search`, `retrieve` and `retrieve_multi`; filtering happens inside `vector_search` and `keyword_search` before the top candidates are taken, so allowed passages refill the slots and nothing disallowed reaches fusion, the reranker, the prompt or a citation. None = no filter (byte-identical); empty or unknown = nothing (no LLM call); a bare string is a TypeError; a file name shared by several documents is a ValueError (pass doc ids).
Friction: T5 had no Score line, so earlier runs skipped it; with every scored task in both repos merged and no open PRs, it was the only unblocked task, so I built it rather than end with NO READY TASK (it also unblocks T6). The Scout should score it. The reviewer found that matching by base name let a same-named file in another folder through (ingest recurses into folders). BM25 term statistics still come from the whole index, so an allowed chunk's score is unchanged by the filter (tested); CLI and MCP don't expose `allowed_docs` yet.
Lesson: an access filter keyed on a display name must refuse names that map to more than one document; test it with two same-named files in different folders.

## 2026-12-12 - T6 - DONE
PR: (see the [loop] T6 PR) | Cycles: 3 | Checks: pytest 105/105, eval hit@k 0.938 / mrr 0.815 (unchanged), done-check pass (new tests/test_readme.py runs every command in the README's offline block with the hash embedder and fails on any command not marked PC-only; it fails on the old README), forge_check pass | Reviewer: APPROVED (four non-blocking nits; three fixed)
README rewritten: pipeline table with rewriting, numeric grounding and access control; results table from real offline runs (sample and hard sets, vector/BM25/hybrid ablation) with the real-embedding row marked run on PC; offline quick-start block; PC-only setup blocks; flags and settings table; MCP server and client config; eval gate; the Forge loop; upgrade note (rebuild old indexes with --reset after the T1 doc-id change; re-ingest parses each file before skipping).
Friction: T6 had no Score line, like T5 before it. Every scored task in both repos is merged and no loop PR is open or sent back, so T6 was the only unblocked task; I built it rather than end with NO READY TASK. The Scout should score unscored tasks. Both repos' TASK.md queues are now empty on main; the open scout PRs (#13 in each repo) hold the next tasks. The README's old results row (0.875 / 0.541) was from before T1 and was stale.
Lesson: make a docs task's Done check a test (run the README's offline commands, require a PC-only marker on the rest) so the docs can't drift from the code.

## 2026-12-17 - scout fix (#16 round 1) - FIX
PR: #16 | Cycles: 1 | Checks: tests 105/105, eval gate pass, forge_check --kind scout pass | Reviewer: APPROVED (its one useful gap, an answerable question missed in both files, added to T18 after)
T15 keeps a doc id's chunks while any other recorded path still has that content, and T18 pins exact signed deltas and the denominators. A probe on main confirmed which T15 cases fail there; two paths share a doc id only when file name and text both match.
Friction: the same probe found a case the fix list didn't name: two files swapping their texts between ingests. An in-place edit that trusts the doc ids read at the start of the run would delete a live document there, so it is now T15 case (7).
Lesson: when ids come from content, a task that deletes by id must test shared content and content that moves between files.

## 2026-12-18 - T15 - DONE
PR: #17 | Cycles: 6 | Checks: pytest 116/116, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: BM25 scores a term found in every document as zero, so keyword-search assertions on a one-file corpus were false failures until the test corpus got unrelated filler files.
Lesson: Give any test that asserts keyword_search finds (or misses) a phrase a corpus of several unrelated documents; with one or two files BM25 IDF is zero.

## 2026-12-18 - T16 - DONE
PR: #18 | Cycles: 4 | Checks: pytest 117/117, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: none; second task of the run, setup shared with T15.
Lesson: A grouped-marker regex must not swallow a thousands-separated number like "[1,000]"; require positive integers in groups and test it.

## 2026-12-18 - T18 - DONE
PR: see branch loop/T18-compare-runs | Cycles: 3 | Checks: pytest 117/117, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: second task of the run, after T17 (#19). The reviewer's nit (a delta that rounds to zero could print `-0.000`) is fixed and tested.
Lesson: any command that must not touch the index should dispatch before `get_settings()`/`Assistant` in cli.main, and its test should patch `Assistant` to raise.

## 2026-12-18 - T17 - DONE
PR: #19 | Cycles: 3 | Checks: pytest 118/118, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: no fix work was due: #13, #15 (doc-assistant) and #17, #20 (forge-lab) are at round 3 (escalated), and forge-lab #29's CONFLICT was already fixed. F9 and F19 have open PRs, so T17 and T18 were the only ready tasks.
Lesson: the reviewer noted a missing or non-UTF-8 eval file still raises a traceback, and splitlines() also splits on \u2028, which could shift line numbers. Both behave as on main; a later task could make `eval` exit 2 on an unreadable file too.

## 2026-12-20 - T19 - DONE
PR: #25 | Cycles: 3 | Checks: pytest 167/167, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: first fixed scout PR forge-lab #33 (round 1). forge-lab #20 (F9) is at round 3 and waits for Andrew; forge-lab main has no other ready task until #33 merges.
Lesson: an existing test that pins the exact set of summary keys must change when a task adds a key on purpose; say so in the PR body so it is not read as editing a test to pass.

## 2026-12-20 - T20 - DONE
PR: #26 | Cycles: 3 | Checks: pytest 178/178, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: no fix work was due: forge-lab #33's round-1 fixes were already pushed at its current head, doc-assistant #25 (T19) awaits review, and forge-lab #20 is needs-andrew. forge-lab has no ready task on main (F25/F26 sit in scout PR #33), so T21 is this run's second task. test_pipeline.py and test_readme.py pinned the old two-tool list and were updated to three, as the new tool requires.
Lesson: pin unchanged tool definitions by recording json.dumps(TOOLS, sort_keys=True) from main into the test before editing the module.

## 2026-12-20 - T21 - DONE
PR: #27 | Cycles: 4 | Checks: pytest 168/168, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: second task of the run, after T20 (#26). As first written, case (5) still passed with prune run before ingest: the moved file's chunks were deleted and re-added under the same ids. Asserting the run's `pruned`, `skipped` and `files` counts made it fail. The reviewer noted that an existing but empty or unmounted folder prunes everything recorded under it, which the task allows.
Lesson: when a test must catch an ordering bug whose end state is the same, assert the run's own counts or log, not only the final index.

## 2026-12-24 - SCOUT#28 - FIX
PR: #28 | Cycles: 1 | Checks: pytest pass, eval gate pass, done-check n/a (task text only), forge_check pass | Reviewer: APPROVED (sonnet, round-1 list vs diff)
Friction: T22 was tightened rather than split, which the verdict allowed; size stays 2.
Lesson: A Done check that quotes stored numbers should say what the file stores and who writes it.

## 2026-12-25 - SCOUT#28 - FIX
PR: #28 | Cycles: 1 | Checks: pytest pass, eval gate pass, done-check n/a (task text only), forge_check pass | Reviewer: NOT APPROVED (220:0 was an exit-2 case), then fixed; APPROVED on task text
Friction: none; the overlap example (3/4/5 chunks for 220:10/40/100 on a 600-word page) was checked against today's chunker before writing it.
Lesson: A Done check that adds a metric or knob should test each one by value, not just the headline row.

## 2026-12-26 - T22 - DONE
PR: #32 | Cycles: 4 | Checks: pytest 238/238, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: the only ready task tonight; every other task in both TASK.md files is merged or has an open PR (F9 is needs-andrew). The task said the summary-keys test would change, but that test covers eval without --answers, and those keys stay the same.
Lesson: When marking or filtering by file name, match the exact doc_name and test a name that only contains the old one (xa_old.txt).

## 2026-12-26 - T23 - DONE
PR: #30 | Cycles: 2 | Checks: tests 217/217, eval gate pass, done-check pass, forge_check pass | Reviewer: APPROVED (sonnet; after it, tests also forbid `get_settings`)
`eval --out` rows carry `hits`; `python -m docqa triage results.json evalset.jsonl` sorts each answerable question into FOUND_TOP / LOW_RANK / WRONG_PAGE / WRONG_DOC. On `evals/hard.jsonl` with the hash embedder: 9 / 4 / 0 / 3, 4 skipped.
Friction: no PR was fixable (every CHANGES REQUESTED PR is at round 3 and escalated). forge-lab #20 has a later non-verdict comment ("Fix for round 4 ...") asking for a code change; ignored, since only Gatekeeper verdicts are acted on. Three ready tasks tied at 11, all in doc-assistant; took T23 (one-night size) first. No existing test pinned the exact row keys, so none changed.
Lesson: none

## 2026-12-26 - T24 - DONE
PR: #31 | Cycles: 4 | Checks: tests 222/222, eval gate pass, done-check pass, forge_check pass | Reviewer: APPROVED (sonnet; after it, query rewriting is pinned off, a missing --out folder exits 2 before building, and the row-count check was added)
`scripts/chunk_sweep.py` on the fixture corpus, hash embedder: 120:20 -> 614 chunks, hit@k 1.000, mrr 0.825; 220:40 -> 554, 0.938, 0.815 (the baseline); 400:60 -> 538, 0.938, 0.846. The real-embedding run is PC-only.
Friction: second task this run (T23 first). The Done check's 600-word page must stay under the .txt pseudo-page size (3000 chars) or the loader splits it and the 3/4/5 counts become 4/4/5; the test uses 2-character words. A grid pair such as `-5:2` must be passed as `--grid=-5:2` or argparse reads it as an option.
Lesson: A test fixture that feeds a loader must fit that loader's page or size limits, or it tests a different shape than the task describes.

## 2026-12-29 - SCOUT - DONE
PR: this scout PR | Cycles: 1 | Checks: forge_check --kind scout, pytest | Reviewer: n/a (task text)
Folded 5 progress files, marked T22-T24 done, added T27 and T28, promoted one Scout lesson. Scout PR #29 (T25, T26) is still at round 3 with `needs-andrew`, so those two stay off main until Andrew decides; T27 and T28 keep the queue stocked.
Friction: only two new doc-assistant tasks this run: the 6-per-run cap was shared with forge-lab, which had no ready task at all.
Lesson: none

## 2026-12-31 - T27 - DONE
PR: #34 | Cycles: 3 | Checks: tests 292/292, eval gate pass (hit@k 0.938, mrr 0.815), done-check pass, forge_check pass | Reviewer: APPROVED (sonnet, blind)
Friction: Byte-identity with main needs main's output; it was recorded from a worktree of origin/main with the same fake client and pinned in tests/golden_t27/.
Lesson: For "byte-identical to main" checks, record main's output once into a golden file before editing, then test the branch against it with the change both off and on.

## 2026-12-31 - T28 - DONE
PR: see [loop] T28 | Cycles: 3 | Checks: pytest 304/304, eval hit@k 0.938 / mrr 0.815, done-check pass, forge_check pass | Reviewer: APPROVED
Friction: argparse wraps help text at hyphens ("query- rewrite"), so the help-text test compares with whitespace stripped. T27 (#34) also edits `answer()` and the `Answer` tail fields, so whichever merges second needs a small conflict merge.
Lesson: to prove "byte-identical to main", run one fake-client script on main before editing and again after, then `cmp` stdout and the --out files.

## 2027-01-01 - T28 - FIX
PR: #35 | Cycles: 1 | Checks: tests 317/317, eval gate pass (hit@k 0.938, mrr 0.815), done-check pass, forge_check pass | Reviewer: not needed (conflict fix, no code change)
Friction: The CONFLICT verdict (11:26Z) was already resolved by a merge commit 80f09c5 pushed at 11:30Z with no FIXED comment or progress entry, so this run only verified it: answer.py keeps both T27's `truncated` and T28's usage fields, and `eval --answers --out` without `--usage` is byte-identical to the new main (T27 included) with the same fake client.
Lesson: After merging main into a PR, comment FIXED in the same run, or the next Builder repeats the verification.

## 2027-01-01 - SCOUT - DONE
PR: this scout PR | Cycles: 1 | Checks: forge_check --kind scout, pytest | Reviewer: n/a (task text)
Folded 3 progress files, marked T27 and T28 done, added T29 and T30 (the uncited-sentence flag and the evidence sentence, rewritten from the stuck Scout PR #29 with one rule family each), promoted one lesson. The backlog idea to answer NOT_FOUND below a best-hit score was not promoted: `Hit.score` is a rank-only RRF value (`1/(k+rank)`), so the top hit scores about the same whether or not the question is answerable.
Friction: none
Lesson: none
