# doc-assistant

RAG over mixed documents with page citations. Package: `docqa/`. Tests run offline.

- Setup: `pip install -r requirements.txt`
- Tests: `pytest -q`
- Quality gate: `python scripts/eval_gate.py` (must pass before any PR)
- Offline mode: `DOCQA_EMBEDDER=hash DOCQA_RERANK=0`; the cloud can't reach Hugging Face.
- Tests use the fake LLM pattern in `tests/test_pipeline.py`; never call the real API in tests.
- Unattended runs follow LOOP.md and take work from TASK.md.
- Work on a `loop/` branch and open a PR; `main` changes only by Andrew's merge.
- Keep functions small and typed; match the existing style.
