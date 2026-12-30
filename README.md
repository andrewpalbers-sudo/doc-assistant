# docqa: ask a pile of documents, get answers with page citations

Drop in a jumble of PDFs, Word files, HTML pages and text (policies, contracts, 10-K filings) and ask
"What is our refund policy?". docqa retrieves the relevant passages, has Claude answer from them only,
and shows the file and page each claim came from. If the documents don't say, it says so.

## How it works

```
files -> load (keep page numbers) -> chunk (per page, overlapping) -> embed (bge-small, local)
      -> Chroma vector DB  +  BM25 keyword index
question -> [optional: LLM rewrites a short question into 2-3 queries]
         -> vector search + keyword search -> reciprocal rank fusion -> (optional) cross-encoder rerank
         -> top 6 passages, numbered -> Claude answers with [n] citations
         -> citations checked, numbers checked against the passages each sentence cites
```

| Stage | Choice | Why |
|---|---|---|
| Loading | PDF, DOCX, HTML, Markdown, text; Word tables kept in place as one row per line, cells joined by ` \| ` | Every chunk keeps its page; table rows stay whole |
| Chunking | ~220 words, 40-word overlap, never crosses a page, file name prepended | Every chunk cites exactly one page; overlap keeps headings with their content |
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) | Free, local, strong for its size, no API key |
| Vector DB | Chroma (persistent), exact cosine search, stable tie-breaks | Same input gives the same ranking every run, so eval changes are real |
| Keyword search | BM25 | Catches exact terms (section numbers, product names) that embeddings blur |
| Fusion | Reciprocal rank fusion | Combines rankings without comparing incompatible scores |
| Reranker | `ms-marco-MiniLM-L-6-v2` cross-encoder | Reads question and passage together; fixes ordering mistakes |
| Query rewriting | Off by default (`DOCQA_REWRITE=1`): questions of 6 words or fewer become 2-3 LLM-written queries fused with RRF | Vague questions miss the documents' own words |
| Generation | Claude, sources numbered, must cite `[n]` | Every claim traceable; invented citations are flagged |
| Numeric grounding | Every number in a sentence must appear in a passage that sentence cites (`$1,200` matches `1200`) | Wrong figures are the most damaging RAG error; this check is free and exact |
| Refusal | Fixed sentence when sources lack the answer | Measurable, so it can be evaluated |
| Access control | `Assistant.ask(question, allowed_docs=[...])` filters both retrievers before ranking | A disallowed passage never reaches the prompt or a citation |

## Results

Corpus: 521 pages in 17 files (PDF, DOCX, HTML, Markdown, text) for a fictional retailer, including an
outdated 2023 return policy that contradicts the current one. Frozen copy: `evals/fixture_corpus/`.

- `evals/sample.jsonl`: 16 answerable questions plus 3 unanswerable ones. The eval gate runs this.
- `evals/hard.jsonl`: 16 answerable plus 4 unanswerable, aimed at weak spots (values inside Word
  tables, old versus current policy, questions that don't use the document's words). Reported, not gated.

Retrieval, top 6 passages, hash embedder (a toy offline embedder) and no reranker:

| Retrieval | sample hit@6 | sample MRR | hard hit@6 | hard MRR |
|---|---|---|---|---|
| vector only (hash embedder) | 0.812 | 0.677 | 0.750 | 0.497 |
| keyword only (BM25) | 0.938 | 0.896 | 0.812 | 0.708 |
| hybrid (RRF) | 0.938 | 0.815 | 0.812 | 0.661 |

With the toy embedder the vector side is weak, so BM25 carries the score and fusion costs some MRR.

Real embeddings (`BAAI/bge-small-en-v1.5`), top 6 passages, same index, reranker off (`DOCQA_RERANK=0`):

| Retrieval | sample hit@6 | sample MRR | hard hit@6 | hard MRR |
|---|---|---|---|---|
| vector only | 1.000 | 0.938 | 1.000 | 0.817 |
| keyword only (BM25) | 0.938 | 0.896 | 0.812 | 0.708 |
| hybrid (RRF) | 1.000 | 0.969 | 1.000 | 0.818 |
| hybrid + cross-encoder rerank | 1.000 | 0.922 | 0.938 | 0.766 |

Run on 2026-12-18 at commit c55131f: Python 3.14.4, Windows (AMD64), 17 files, 521 pages, 554 chunks;
reranker `ms-marco-MiniLM-L-6-v2`. Reproduce with `python -m docqa eval evals/sample.jsonl --ablate`
after a normal ingest, once with `DOCQA_RERANK=0` and once with `DOCQA_RERANK=1`. With `DOCQA_RERANK=1`
the reranker runs inside every row of the ablation table, so only the `DOCQA_RERANK=0` run is a clean
retriever comparison.

95% bootstrap intervals (`scripts/bootstrap_ci.py`, 10,000 resamples, seed 0), real embeddings, reranker off.
"MRR vs hybrid" is the paired difference on the same questions:

| Retrieval | sample MRR | vs hybrid | hard MRR | vs hybrid |
|---|---|---|---|---|
| vector only | 0.938 [0.844, 1.000] | -0.031 [-0.094, 0.000] | 0.817 [0.650, 0.958] | -0.001 [-0.163, +0.148] |
| keyword only (BM25) | 0.896 [0.729, 1.000] | -0.073 [-0.208, 0.000] | 0.708 [0.500, 0.896] | -0.109 [-0.260, 0.000] |
| hybrid (RRF) | 0.969 [0.906, 1.000] | | 0.818 [0.677, 0.938] | |

Every interval is wide, and every paired difference against hybrid has an upper or lower bound at or
across zero. With 16 answerable questions per set these runs show that BM25 alone is weaker, not that
hybrid beats vector. The rerank-on and rerank-off MRR intervals overlap heavily too (hybrid on sample:
0.922 [0.812, 1.000] with the reranker, 0.969 [0.906, 1.000] without), so the reranker result is a
consistent direction across both sets plus one lost question, not a significant effect.

Chunk size is the one retrieval setting not yet measured with real embeddings. `scripts/chunk_sweep.py`
builds a fresh temporary index for each `chunk_words:overlap_words` pair and prints chunks, hit@k, MRR
and context precision per pair. It defaults to the offline hash embedder; the real-embedding run is:

```powershell
# PC-only: downloads the embedding model
python scripts/chunk_sweep.py --corpus evals/fixture_corpus --evalset evals/sample.jsonl --grid 120:20,220:40,400:60 --embedder fastembed --out sweep.json
```

What the numbers say:

- **Vector search does most of the work.** Fusing BM25 adds about 0.03 MRR on the sample set and nothing
  measurable on the hard set; the intervals above show those differences are inside noise.
- **The reranker lowered the scores here.** MRR fell on both sets, and hard hit@6 fell from 1.000 to 0.938.
  The one lost question is "Is the transit subsidy taken out before or after tax?": the correct passage
  (Employee Handbook p.9) is ranked first by both retrievers, but the cross-encoder pushes it out of the top 6
  in favour of Region operations-manual pages. This corpus pads every page with near-identical boilerplate
  sentences, which may be what the cross-encoder is matching on; that is a hypothesis and has not been
  tested. Treat it as a result for this synthetic corpus, not a general claim about rerankers.
  `DOCQA_RERANK` now defaults to `0`.

## Try it offline (no API key, no model download)

This runs anywhere, including a cloud sandbox that can't reach Hugging Face. It uses the hash embedder,
no reranker and the frozen corpus. PowerShell users set the variables with `$env:DOCQA_EMBEDDER="hash"` and so on.

```bash
export DOCQA_EMBEDDER=hash DOCQA_RERANK=0 DOCQA_INDEX_DIR=data/index_hash
python -m docqa ingest evals/fixture_corpus --reset
python -m docqa docs
python -m docqa search "refund policy" -k 3
python -m docqa eval evals/sample.jsonl
python -m docqa eval evals/sample.jsonl --ablate
python -m docqa eval evals/hard.jsonl
python scripts/eval_gate.py
python -m docqa mcp
pytest -q
```

`python -m docqa mcp` waits for MCP messages on stdin (see below); press Ctrl+D (Ctrl+Z, Enter on Windows) to quit.

## Setup on your PC (Windows, PowerShell)

These need the real embedding models (~200 MB, downloaded on first ingest from Hugging Face) or an
Anthropic API key, so they are PC-only.

```powershell
# PC-only: needs the model download or an API key
git clone https://github.com/andrewpalbers-sudo/doc-assistant; cd doc-assistant
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then paste your key from console.anthropic.com into .env
python scripts/make_sample_corpus.py                       # builds the 521-page test corpus in data/sample_corpus
python -m docqa ingest data/sample_corpus                  # first run downloads the models
python -m docqa ask "What is our refund policy?"
python -m docqa eval evals/sample.jsonl                    # retrieval metrics, free
python -m docqa eval evals/sample.jsonl --answers          # answer metrics, uses the API (~$0.10)
python -m docqa eval evals/sample.jsonl --answers --judge  # adds an LLM faithfulness grade per answer
streamlit run app.py                                       # upload and ask in the browser
```

Real documents (PC-only, needs the SEC website):

```powershell
# PC-only: downloads from SEC EDGAR
python scripts/download_sec_10ks.py "Your Name you@example.com" AAPL NVDA COST
python -m docqa ingest data/sec_10k
```

### Upgrading an older index

Doc ids changed in T1: they now come from the file name and its text, not the file bytes (PDF and DOCX
files carry timestamps, so the old ids changed whenever a file was regenerated). An index built before
that must be rebuilt once:

```powershell
# PC-only: rebuilds your real-embedding index
python -m docqa ingest data/sample_corpus --reset
```

Re-ingesting a folder now parses every file before deciding to skip it, because the id comes from the
text. Unchanged files are still skipped, but a large re-ingest takes as long as the parsing does.

An edited file replaces its earlier version: the index records which file path holds each document
(`sources.json`), and when a path's text changes, the old chunks are removed once no other recorded path
still has that text. Indexes built before paths were recorded keep their old versions until `--reset`.
Deleting a file removes its chunks only with `ingest <folder> --prune`: after the normal ingest, every
recorded path under that folder that no longer exists is forgotten, and its chunks go once no other recorded
path still has that text. A file that still exists but fails to load keeps its chunks, paths outside the
folder are never touched, and documents from indexes built before paths were recorded are never pruned.
`--prune` needs an existing folder and cannot be combined with `--reset`.

Old versions can be marked as replaced: put `supersedes.json` at the root of the folder you ingest, mapping an
old file name to its replacement, e.g. `{"Return_Policy_2023_OLD.pdf": "Refund_Policy_2026.pdf"}`. The pairs
are kept in the index (`superseded.json`; a later ingest replaces the pair for the same old name, `--reset`
clears them). The model then sees `SUPERSEDED by <new name>` on an old source, or just `SUPERSEDED` when the
replacement is not among the passages it was shown (so `allowed_docs` never leaks an out-of-scope file name).
A malformed file (not an object, a non-string or path name, a file superseding itself, a cycle) stops `ingest`
with exit code 2 before anything is read or changed.

## Flags and settings

| Command or setting | What it does |
|---|---|
| `ingest <folder> [--reset]` | Index every supported file under the folder; `--reset` deletes the index first |
| `ingest <folder> --prune` | Also remove the chunks of files deleted from that folder; stats gain `pruned` (chunks removed) |
| `ask "<question>"` | Answer with citations; warns on invented citations, ungrounded answers and unsupported numbers |
| `search "<query>" [-k N]` | Retrieval only, no API call (unless `DOCQA_REWRITE=1`) |
| `eval <file>` | hit@6, MRR and context precision (share of returned hits that are a right passage) over a JSONL eval set |
| `eval <file> --answers` | Also generates answers: grounded share, keyword share, refusal rate on unanswerable questions, `numbers` (share of answers with no unsupported figure) and `superseded_cited` (share of answerable questions whose answer cites a SUPERSEDED file) |
| `eval <file> --answers --judge` | Second LLM call grades each answer SUPPORTED / PARTIAL / UNSUPPORTED against its cited passages; reports the share SUPPORTED |
| `eval <file> --ablate` | Markdown table of vector-only, keyword-only and hybrid retrieval on the same index |
| `eval <file> --out results.json` | Write the full results as JSON |
| `docs` | List indexed documents with page counts |
| `mcp` | MCP server on stdio |
| `DOCQA_EMBEDDER` | `fastembed` (default, real model) or `hash` (offline toy embedder) |
| `DOCQA_EMBED_MODEL`, `DOCQA_RERANK_MODEL` | Which fastembed embedding and cross-encoder models to use (defaults above) |
| `DOCQA_RERANK` | `0` (default) or `1` to rerank with the cross-encoder; always off with the hash embedder. Off by default because it lowered MRR on the bundled corpus (see Evals) |
| `DOCQA_REWRITE`, `DOCQA_REWRITE_MAX_WORDS` | Query rewriting on/off (default off) and the question length that triggers it (default 6) |
| `DOCQA_INDEX_DIR` | Where the index lives (default `data/index`) |
| `DOCQA_LLM_MODEL` | Claude model for answers, rewriting and judging |
| `DOCQA_CHUNK_WORDS`, `DOCQA_OVERLAP_WORDS` | Chunk size and overlap (defaults 220 and 40) |

Access control is in the Python API only for now: `Assistant.ask(question, allowed_docs=[...])` and
`Assistant.search(...)` take file names or doc ids. A file name shared by two documents in different
folders is refused; pass doc ids instead.

## MCP server

`python -m docqa mcp` speaks the Model Context Protocol (JSON-RPC 2.0, one message per line on stdio), so
any MCP client can search the index with page citations. Tools:

- `search_documents(query, k=6)`: passages best first, each with rank, file, page, text and score
- `list_documents()`: every indexed file with its page count
- `get_page(file, page)`: every passage stored for one page of one file, in index order, so a client can
  read the whole page a search result cites (reads the index only: no embedding, search or model call)

Bad input (empty query, `k` outside 1-20, wrong types, a file or page with no passages, a file name shared
by several documents) comes back as a tool error the client's model can
fix, not a crash. To add it to an MCP client, point the client at the command, for example:

```json
{"mcpServers": {"docqa": {"command": "python", "args": ["-m", "docqa", "mcp"],
  "env": {"DOCQA_INDEX_DIR": "C:/path/to/doc-assistant/data/index"}}}}
```

## Tests and the eval gate

- `pytest -q` runs offline (hash embedder, fake LLM client), so it needs no key or downloads.
- `python scripts/eval_gate.py` ingests the frozen corpus with the hash embedder, runs
  `evals/sample.jsonl`, and fails if hit@6 or MRR drops below `evals/baseline.json`
  (currently 0.938 / 0.815). Ranking is exact and repeatable, so one run is enough and any change is real.
- `tests/test_readme.py` runs every command in the offline block above and checks that every other
  command in this README is marked PC-only, so this file can't drift from the code.

## How it is built: an overnight loop

Most features since the first version were built by scheduled Claude agents, not typed by hand. The
loop is called Forge, and its rules live in the
[forge-lab](https://github.com/andrewpalbers-sudo/forge-lab) repo:

1. `TASK.md` holds scored tasks, each with a Done check anyone can run offline.
2. A Builder agent claims one task, builds it on a `loop/` branch, runs the tests, the eval gate and the
   Done check, has a fresh reviewer agent check the diff, and opens a pull request.
3. A Gatekeeper agent re-runs every check itself and squash-merges only what passes; anything touching
   the gate, the eval data or the rules goes to Andrew.
4. A Scout agent adds new tasks and turns repeated mistakes into lessons the next Builder reads first.

`LOOP.md` holds this repo's checks for that loop; `PROGRESS.md` and `progress/` log every run.

## Known limits and next steps

- Scanned PDFs have no text layer and need OCR (flagged at ingest).
- Numeric questions over large financial tables are still the weakest case.
- The faithfulness judge and query rewriting have only been tested with a fake client here; their
  real-API numbers are a PC job.
- Next: expose `allowed_docs` in the CLI and MCP server, test why the reranker hurts (a corpus without boilerplate filler, or a different cross-encoder), and grow the eval sets (16 answerable questions per set is too few to separate retrievers).
