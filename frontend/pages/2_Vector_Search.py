"""Streamlit Page 2: Vector search over indexed chunks with citations."""

from __future__ import annotations

import streamlit as st

from backend.database.vector_store import get_vector_store

st.set_page_config(page_title="Vector Search | ASDA", layout="wide")
st.title("Semantic Evidence Search")

if "vector_store" not in st.session_state:
    st.session_state["vector_store"] = get_vector_store()
store = st.session_state["vector_store"]

query = st.text_input("Evidence Query", value="confidence intervals and statistical validation")
col1, col2 = st.columns(2)
top_k = col1.slider("Top-K passages", min_value=1, max_value=20, value=5)
source_filter = col2.selectbox("Source filter", options=["all", "arxiv", "pubmed", "manual"])

if st.button("Search"):
    results = store.search_chunks(
        query=query,
        top_k=top_k,
        source=None if source_filter == "all" else source_filter,
    )
    if not results:
        st.warning("No matching chunks found. Ingest papers first on the Ingestion page.")
    for idx, ev in enumerate(results, start=1):
        badge = "PREPRINT" if ev.publication_status == "preprint" else ev.publication_status.upper()
        with st.expander(f"[{idx}] {ev.title} — score={ev.score:.4f} ({badge})", expanded=idx <= 3):
            st.markdown(
                f"**Paper ID:** `{ev.paper_id}` | **Source:** `{ev.source}` | "
                f"**Page:** `{ev.page_number}` | **Section:** `{ev.section}`"
            )
            if ev.figure_table_id:
                st.markdown(f"**Table/Figure:** `{ev.figure_table_id}`")
            st.write(ev.content)
            if ev.url:
                st.markdown(f"[Source Link]({ev.url})")
