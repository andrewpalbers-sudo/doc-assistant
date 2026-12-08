---
name: doc-assistant
description: Use when Andrew wants to ask questions of a folder of documents (PDF, Word, HTML, text) with page-level citations, add documents to that index, or measure retrieval quality, using his docqa project.
---

# Doc Assistant (docqa)

Runs Andrew's RAG project in the `doc-assistant` repo. Claude operates it; it does not replace it.

## Commands (run from the repo root, venv active)
- Index a folder: `python -m docqa ingest <folder>` (add `--reset` to rebuild from scratch, required after changing the embedder)
- Ask: `python -m docqa ask "<question>"` prints the answer, then each citation as file, page and passage
- Retrieval only, no API cost: `python -m docqa search "<query>" -k 6`
- List indexed docs: `python -m docqa docs`
- Evals: `python -m docqa eval evals/sample.jsonl` (retrieval only) or add `--answers` (uses the API)
- UI: `streamlit run app.py`

## Rules
- Report answers with their citations exactly as printed. If the CLI prints a grounding warning, say so; do not smooth it over.
- If the answer is "The documents don't cover this.", say that plainly; do not answer from general knowledge.
- Before changing chunking, embeddings, fusion or reranking, run the eval and record hit@k and MRR. Run it again after. Keep the change only if the numbers improve or hold.
- Never commit `.env` or anything under `data/`.
