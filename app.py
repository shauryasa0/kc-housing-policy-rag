"""Streamlit UI. Run: streamlit run app.py  (Hugging Face Spaces entry point)."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from kcrag.retrieve import Retriever

INDEX_DIR = Path(os.environ.get("KCRAG_INDEX", "data/index"))
st.set_page_config(page_title="King County Homelessness Policy Q&A", layout="wide")


@st.cache_resource
def load() -> Retriever:
    return Retriever.load(INDEX_DIR)


st.title("King County Homelessness Policy Q&A")
st.caption("Answers come only from public KCRHA reports (2016 to 2026) and cite the report and page. "
           "Independent project; not affiliated with KCRHA.")

examples = ["How many people were experiencing homelessness in King County in 2026?",
            "What share of the unsheltered population lives in vehicles?",
            "What are the goals of the KCRHA Five-Year Plan?"]
q = st.text_input("Ask a question", placeholder=examples[0])
cols = st.columns(3)
for col, ex in zip(cols, examples, strict=True):
    if col.button(ex, use_container_width=True):
        q = ex
mode = st.sidebar.radio("Retrieval", ["hybrid", "dense", "bm25"])
k = st.sidebar.slider("Passages", 3, 10, 6)
have_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
if not have_key:
    st.sidebar.warning("No ANTHROPIC_API_KEY set: showing retrieved passages only.")

if q:
    hits = load().search(q, k=k, mode=mode)
    if have_key:
        from kcrag.generate import answer

        with st.spinner("Reading the reports..."):
            a = answer(q, hits)
        st.markdown(a.text)
        for c in a.citations:
            pages = c.page_start if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"
            link = f"[{c.title}]({c.url}#page={c.page_start})"
            st.markdown(f"**[{c.n}]** {link}, p. {pages}: “{c.quote[:220]}”")
    st.subheader("Retrieved passages")
    for h in hits:
        c = h.chunk
        with st.expander(f"{h.rank}. {c.title} ({c.year}) · {c.section[:80]} · p. {c.page_start}"):
            st.markdown(c.text if c.kind == "table" else c.text[:1500])
            st.caption(f"retriever ranks: {h.sources}")
