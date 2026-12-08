"""Streamlit UI: upload documents, ask questions, see exactly where each answer came from.

Run:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from docqa.config import get_settings
from docqa.pipeline import Assistant

UPLOAD_DIR = Path("data/uploads")

st.set_page_config(page_title="Document Assistant", layout="wide")


@st.cache_resource
def get_assistant():
    return Assistant(get_settings())


a = get_assistant()

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader(
        "Upload PDF, Word, HTML, text or Markdown",
        type=["pdf", "docx", "txt", "md", "html", "htm"],
        accept_multiple_files=True,
    )
    if files and st.button(f"Index {len(files)} file(s)", type="primary"):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        log = []
        with st.spinner("Reading, chunking and embedding..."):
            for f in files:
                (UPLOAD_DIR / f.name).write_bytes(f.getbuffer())
            stats = a.ingest(UPLOAD_DIR, log=log.append)
        st.success(f"Added {stats['files']} files, {stats['chunks']} chunks ({stats['skipped']} already indexed)")
        for line in log:
            st.caption(line)
    docs = a.index.documents()
    st.caption(f"{len(docs)} documents, {len(a.index.chunks)} chunks indexed")
    with st.expander("Indexed documents"):
        for name, pages in sorted(docs.items()):
            st.write(f"{name} ({pages} p.)")

st.title("Ask your documents")
q = st.text_input("Question", placeholder="What is our refund policy?")
if q:
    with st.spinner("Retrieving and answering..."):
        ans = a.ask(q)
    st.markdown(ans.text)
    if not ans.grounded:
        st.warning("This answer is not fully supported by the retrieved sources.")
    if ans.citations:
        st.subheader("Sources")
        for c in ans.citations:
            with st.expander(f"[{c.n}] {c.doc_name}, page {c.page}"):
                st.write(c.passage)
    with st.expander("Retrieval details (all passages the model saw)"):
        for i, h in enumerate(ans.hits, 1):
            st.markdown(f"**[{i}] {h.chunk.doc_name} p.{h.chunk.page}** · vector rank {h.vector_rank}, keyword rank {h.keyword_rank}")
            st.caption(h.chunk.text[:600])
