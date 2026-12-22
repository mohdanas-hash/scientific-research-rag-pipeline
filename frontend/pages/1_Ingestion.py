"""Streamlit Page 1: arXiv & PubMed ingestion + PDF extraction."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from backend.database.vector_store import get_vector_store
from backend.ingestion.pdf_processor import PDFProcessor
from backend.ingestion.pipeline import ingest_papers

st.set_page_config(page_title="Ingestion | ASDA", layout="wide")
st.title("Literature Ingestion & PDF Extraction")

if "vector_store" not in st.session_state:
    st.session_state["vector_store"] = get_vector_store()
store = st.session_state["vector_store"]

with st.form("ingest_form"):
    query = st.text_input("Research Topic / Query", value="retrieval augmented generation")
    col1, col2 = st.columns(2)
    sources = col1.multiselect("Sources", options=["arxiv", "pubmed"], default=["arxiv", "pubmed"])
    max_results = col2.number_input("Max results per source", min_value=1, max_value=50, value=5)
    download_pdfs = st.checkbox("Download permitted PDFs and extract with PyMuPDF", value=False)
    submitted = st.form_submit_button("Run Ingestion")

if submitted:
    if not sources:
        st.error("Select at least one source.")
    else:
        with st.spinner("Fetching, deduplicating, and indexing papers..."):
            summary = ingest_papers(
                query=query,
                max_results_per_source=int(max_results),
                sources=tuple(sources),
                download_pdfs=download_pdfs,
                vector_store=store,
            )
        st.success(
            f"Stored {summary['unique_papers']} unique papers "
            f"({summary['duplicates_removed']} duplicates removed, {summary['chunks_stored']} chunks)."
        )
        if summary["errors"]:
            st.warning("Source warnings: " + " | ".join(summary["errors"]))
        st.json(summary)

st.divider()
st.subheader("Upload a PDF for PyMuPDF Extraction")
uploaded = st.file_uploader("Choose a PDF file", type=["pdf"])
custom_paper_id = st.text_input("Paper ID for uploaded PDF", value="manual:uploaded_paper")
if uploaded and st.button("Extract PDF Chunks"):
    processor = PDFProcessor()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(uploaded.read())
        tmp_path = Path(tmp.name)
    try:
        chunks = processor.extract_from_pdf(tmp_path, paper_id=custom_paper_id)
        store.upsert_chunks(chunks)
        st.success(f"Extracted and indexed {len(chunks)} elements with page provenance.")
        st.dataframe([c.to_dict() for c in chunks[:20]], use_container_width=True)
    except Exception as exc:
        st.error(f"PDF extraction failed: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)

st.divider()
st.subheader("Indexed Papers")
papers = store.list_papers(limit=100)
if papers:
    st.dataframe(
        [
            {
                "paper_id": p.paper_id,
                "source": p.source,
                "publication_status": p.publication_status,
                "title": p.title,
                "published_at": p.published_at,
                "doi": p.doi,
            }
            for p in papers
        ],
        use_container_width=True,
    )
else:
    st.info("No papers indexed yet.")
