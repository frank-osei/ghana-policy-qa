"""Ghana Budget Q&A: ask the 2027 Budget Statement, get answers with page citations.

    uv run streamlit run app.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from policyqa.answer import NOT_FOUND, ask_gemini, cited_sources  # noqa: E402
from policyqa.chunking import cite  # noqa: E402
from policyqa.search import Retriever, load_chunks  # noqa: E402

PDF_URL = "https://mofep.gov.gh/publications/budget-statements"
MAX_QUESTIONS_PER_VISIT = 15
EXAMPLES = [
    "What will the national daily minimum wage be in 2027?",
    "How much is allocated to the Big Push programme in 2027?",
    "How many pupils are fed every day under the School Feeding Programme?",
    "What was the debt-to-GDP ratio at the end of October 2026?",
]

st.set_page_config(page_title="Ghana Budget 2027 Q&A", page_icon="🇬🇭")


@st.cache_resource(show_spinner="Loading the budget...")
def get_retriever():
    chunks = load_chunks(ROOT / "data" / "chunks.jsonl")
    path = ROOT / "data" / "embeddings.npy"
    if path.exists():
        from policyqa.embed import Embedder

        return Retriever(chunks, np.load(path), Embedder())
    return Retriever(chunks)


def get_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


st.title("Ask Ghana's 2027 Budget")
st.write(
    "Answers come only from the **2027 Budget Statement and Economic Policy**, "
    "with the page they came from. Check any answer against the "
    f"[official PDF]({PDF_URL})."
)

retriever = get_retriever()
api_key = get_api_key()

with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Search method",
        retriever.modes,
        index=len(retriever.modes) - 1,
        help="keyword matches words, meaning matches ideas, hybrid uses both.",
    )
    k = st.slider("Passages to read", 3, 8, 5)
    st.caption("Built by Frank Osei Afful. Week 4 of a 12-week AI build challenge.")
    st.caption("[Code on GitHub](https://github.com/frank-osei/ghana-policy-qa)")

st.write("Try one:")
cols = st.columns(2)
for i, example in enumerate(EXAMPLES):
    if cols[i % 2].button(example, use_container_width=True):
        st.session_state["question"] = example

question = st.text_input("Your question", key="question", max_chars=300)

if question:
    st.session_state.setdefault("asked", 0)
    chunks = retriever.search(question, k=k, mode=mode)

    if not api_key:
        st.warning("No Gemini API key is set, so here are the matching passages only.")
    elif st.session_state["asked"] >= MAX_QUESTIONS_PER_VISIT:
        st.warning("You've reached the limit for this visit. Here are the matching passages.")
    else:
        st.session_state["asked"] += 1
        with st.spinner("Reading the budget..."):
            try:
                answer = ask_gemini(question, chunks, api_key)
            except Exception as error:  # quota, network, busy servers
                answer = None
                st.error(f"The AI model didn't answer ({type(error).__name__}). Try again in a minute.")
        if answer:
            st.subheader("Answer")
            st.markdown(answer)
            used = cited_sources(answer, chunks)
            if used:
                st.markdown("**Sources:** " + "; ".join(f"[S{n}] {cite(c)}" for n, c in used))
            elif answer.strip() != NOT_FOUND:
                st.caption("The answer didn't cite a source, so check the passages below.")

    st.subheader("Passages the answer was based on")
    for i, chunk in enumerate(chunks, start=1):
        with st.expander(f"[S{i}] {cite(chunk)}"):
            st.text(chunk["text"])
