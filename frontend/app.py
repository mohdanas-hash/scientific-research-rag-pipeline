"""Streamlit dashboard entrypoint for Autonomous Scientific Discovery Agent."""

from __future__ import annotations

import streamlit as st

from backend.database.connection import check_connection
from backend.database.vector_store import get_vector_store
from backend.execution.sandbox import DockerSandbox
from backend.tracking import ExperimentTracker

st.set_page_config(
    page_title="Autonomous Scientific Discovery Agent",
    page_icon="🔬",
    layout="wide",
)

st.title("Autonomous Scientific Discovery Agent")
st.caption("Person 2 Engineering Dashboard — Ingestion, Vector Search, Sandbox Execution & Tracking")

if "vector_store" not in st.session_state:
    st.session_state["vector_store"] = get_vector_store()

store = st.session_state["vector_store"]
tracker = ExperimentTracker()

col1, col2, col3, col4 = st.columns(4)
pg_ok = check_connection()
docker_ok = DockerSandbox.is_docker_available()
papers = store.list_papers(limit=1000)
experiments = store.list_experiment_results(limit=1000)

col1.metric("PostgreSQL + pgvector", "Connected" if pg_ok else "In-Memory Fallback")
col2.metric("Docker Sandbox", "Available" if docker_ok else "CLI Not Found")
col3.metric("Indexed Papers", len(papers))
col4.metric("Experiments Logged", len(experiments))

st.divider()
st.subheader("Workflow Modules")
st.markdown(
    """
- **1_Ingestion** — Search arXiv & PubMed, deduplicate records, extract PDFs via PyMuPDF, and inspect publication status (`preprint` vs `peer_reviewed`).
- **2_Vector_Search** — Run semantic retrieval over indexed chunks with `paper_id`, page number, section, and similarity score.
- **3_Experiments** — Validate and run `ExperimentRequest` payloads in the restricted Docker sandbox and inspect `ExperimentResult`, metrics, logs, and artifacts.
- **4_Reports** — Inspect pipeline/MLflow run history, citations, critic verdicts, and download generated Markdown/LaTeX drafts.
"""
)

local_runs = tracker.read_local_runs(limit=10)
if local_runs:
    st.subheader("Recent Tracking Runs (Local Fallback Ledger)")
    st.dataframe(local_runs, use_container_width=True)
else:
    st.info("No runs logged yet. Use **1_Ingestion** or **3_Experiments** to start.")
