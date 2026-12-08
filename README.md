# docqa: ask a pile of documents, get answers with page citations

Drop in a jumble of PDFs, Word files, HTML pages and text (policies, contracts, 10-K filings) and ask
"What is our refund policy?". docqa retrieves the relevant passages, has Claude answer from them only,
and shows the file and page each claim came from. If the documents don't say, it says so.

## How it works

```
files -> load (keep page numbers) -> chunk (per page, overlapping) -> embed (bge-small, local)
      -> Chroma vector DB  +  BM25 keyword index
question -> vector search + keyword search -> reciprocal rank fusion -> cross-encoder rerank
         -> top 6 passages, numbered -> Claude answers with [n] citations -> citations checked
```

| Stage | Choice | Why |
|---|---|---|
| Chunking | ~220 words, 40-word overlap, never crosses a page, file name prepended | Every chunk cites exactly one page; overlap keeps headings with their content |
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) | Free, local, strong for its size, no API key |
| Vector DB | Chroma (persistent, cosine) | Simple, embedded, no server |
| Keyword search | BM25 | Catches exact terms (section numbers, product names) that embeddings blur |
| Fusion | Reciprocal rank fusion | Combines rankings without comparing incompatible scores |
| Reranker | `ms-marco-MiniLM-L-6-v2` cross-encoder | Reads question and passage together; fixes ordering mistakes |
| Generation | Claude, sources numbered, must cite `[n]` | Every claim traceable; invented citations are flagged |
| Refusal | Fixed sentence when sources lack the answer | Measurable, so it can be evaluated |

## Results

Eval set: 16 answerable questions plus 3 unanswerable ones over a 521-page mixed corpus
(17 files: PDF, DOCX, HTML, Markdown, text; one outdated policy that contradicts the current one).

| Configuration | hit@6 | MRR |
|---|---|---|
| Toy hash embedder + BM25, no reranker (baseline) | 0.875 | 0.541 |
| bge-small + BM25 + reranker | _run on your machine and fill in_ | |

## Setup (Windows, PowerShell)

```powershell
git clone https://github.com/andrewpalbers-sudo/doc-assistant; cd doc-assistant
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then paste your key from console.anthropic.com into .env
python scripts/make_sample_corpus.py                       # builds the 521-page test corpus
python -m docqa ingest data/sample_corpus                  # first run downloads ~200 MB of models
python -m docqa ask "What is our refund policy?"
python -m docqa eval evals/sample.jsonl                    # retrieval metrics, free
python -m docqa eval evals/sample.jsonl --answers          # answer metrics, uses the API (~$0.10)
streamlit run app.py                                       # upload and ask in the browser
```

Real documents: `python scripts/download_sec_10ks.py "Your Name you@email.com" AAPL NVDA COST`, then
`python -m docqa ingest data/sec_10k`.

## Tests

`pytest -q` runs offline (hash embedder, fake LLM), so it needs no key or downloads.

## Known limits and next steps

- Scanned PDFs have no text layer and need OCR (flagged at ingest).
- Tables are read as text; numeric questions over large financial tables are the weakest case.
- Next: an LLM-as-judge faithfulness check, query rewriting for vague questions, and per-document access control.
