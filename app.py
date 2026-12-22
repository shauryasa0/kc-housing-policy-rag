"""Streamlit UI. Run: streamlit run app.py  (Hugging Face Spaces entry point)."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from kcrag.generate import ABSTAIN
from kcrag.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
INDEX_DIR = Path(os.environ.get("KCRAG_INDEX", ROOT / "data/index"))
st.set_page_config(page_title="King County Homelessness Policy Q&A", layout="wide")

# Streamlit Community Cloud: copy the key from the app's Secrets into the environment.
try:
    if "ANTHROPIC_API_KEY" in st.secrets and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]
except Exception:  # no secrets file configured
    pass


@st.cache_resource(show_spinner="Loading models...")
def load() -> Pipeline:
    return Pipeline(INDEX_DIR)


st.title("King County Homelessness Policy Q&A")
st.caption("Answers come only from public KCRHA reports (2016 to 2026) and cite the report and page. "
           "Independent project; not affiliated with KCRHA.")

examples = ["How many people were living unsheltered in Seattle in 2026?",
            "What share of unsheltered families live in a car, truck, or van?",
            "What are the three levels of KCRHA's Five-Year Plan approach?"]
q = st.text_input("Ask a question", placeholder=examples[0])
cols = st.columns(3)
for col, ex in zip(cols, examples, strict=True):
    if col.button(ex, use_container_width=True):
        q = ex
k = st.sidebar.slider("Passages", 3, 10, 5)
have_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
if not have_key:
    st.info("Search-only demo: AI-written answers are turned off, so results show the most relevant "
            "report passages, each with its report and page.")

if q:
    with st.spinner("Searching the reports..."):
        r = load().ask(q, k=k, generate=have_key)
    if r.p_answerable is not None:
        st.sidebar.metric("P(answerable)", f"{r.p_answerable:.2f}")
    if r.abstained and r.answer is None:
        st.info(f"{ABSTAIN} (The answerability model judged the retrieved passages unlikely to "
                f"contain the answer.)")
    elif not have_key:
        st.caption(f"Answerability model: {r.p_answerable:.0%} likely the reports cover this.")
    elif r.answer is not None:
        st.markdown(r.answer.text)
        for c in r.answer.citations:
            pages = c.page_start if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"
            link = f"[{c.title}]({c.url}#page={c.page_start})"
            st.markdown(f"**[{c.n}]** {link}, p. {pages}: “{c.quote[:220]}”")
    st.subheader("Retrieved passages")
    for h in r.hits:
        c = h.chunk
        with st.expander(f"{h.rank}. {c.title} ({c.year}) · {c.section[:80]} · p. {c.page_start}"):
            st.markdown(c.text if c.kind == "table" else c.text[:1500])
            st.markdown(f"[Open the report at page {c.page_start}]({c.url}#page={c.page_start})")
