"""Streamlit Page 4: Run logs, MLflow tracking, citations, and generated reports."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from backend.tracking import ExperimentTracker
from config import settings

st.set_page_config(page_title="Reports & Tracking | ASDA", layout="wide")
st.title("Reports, Citations & MLflow Tracking")

tracker = ExperimentTracker()
st.markdown(f"**MLflow Tracking URI:** `{settings.mlflow_tracking_uri}`")
st.markdown(f"**Experiment Name:** `{settings.mlflow_experiment_name}`")

st.divider()
st.subheader("Generated Research Reports")
reports_dir = settings.artifacts_dir / "reports"
report_files = sorted(reports_dir.glob("*")) if reports_dir.exists() else []
if not report_files:
    st.info(
        "No research drafts found yet in `artifacts/reports/`. "
        "Person 1's Synthesis Agent writes Markdown/LaTeX drafts here."
    )
else:
    selected = st.selectbox("Select report", options=report_files, format_func=lambda p: p.name)
    content = selected.read_text(encoding="utf-8", errors="replace")
    st.download_button("Download Report", data=content, file_name=selected.name)
    if selected.suffix.lower() == ".md":
        st.markdown(content)
    else:
        st.code(content, language="latex" if selected.suffix.lower() == ".tex" else None)

st.divider()
st.subheader("Tracking Ledger (Local JSONL Fallback)")
runs = tracker.read_local_runs(limit=50)
if runs:
    st.dataframe(runs, use_container_width=True)
else:
    st.info("No local fallback tracking runs recorded.")
