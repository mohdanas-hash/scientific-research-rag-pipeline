"""Streamlit Page 3: Experiment execution, metrics, logs, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from backend.database.vector_store import get_vector_store
from backend.execution.experiment_runner import ExperimentRunner
from backend.schemas import ExperimentRequest

st.set_page_config(page_title="Experiments | ASDA", layout="wide")
st.title("Sandboxed Experiment Runner")

if "vector_store" not in st.session_state:
    st.session_state["vector_store"] = get_vector_store()
store = st.session_state["vector_store"]
runner = ExperimentRunner(vector_store=store)

with st.form("experiment_form"):
    exp_id = st.text_input("Experiment ID", value="exp-demo-001")
    hyp_id = st.text_input("Hypothesis ID", value="hyp-001")
    dataset_ref = st.text_input("Dataset Ref", value="synthetic-demo-v1")
    template_ref = st.text_input(
        "Code / Template Ref",
        value="backend/execution/templates/baseline_stats.py",
    )
    params_raw = st.text_area(
        "Parameters (JSON)",
        value=json.dumps(
            {
                "baseline": [0.71, 0.73, 0.72, 0.74],
                "treatment": [0.78, 0.80, 0.79, 0.81],
            },
            indent=2,
        ),
    )
    submitted = st.form_submit_button("Validate & Execute in Docker Sandbox")

if submitted:
    try:
        params = json.loads(params_raw)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON parameters: {exc}")
        st.stop()

    req = ExperimentRequest(
        experiment_id=exp_id,
        hypothesis_id=hyp_id,
        dataset_ref=dataset_ref,
        code_or_template_ref=template_ref,
        parameters=params,
    )
    result = runner.run(req, dataset_version=dataset_ref)
    if result.status == "succeeded":
        st.success(f"Experiment `{result.experiment_id}` succeeded in {result.duration_seconds}s.")
    elif result.status == "rejected":
        st.error(f"Rejected by safety validator: {result.error_message}")
    else:
        st.warning(f"Experiment ended with status `{result.status}`: {result.error_message}")
    st.json(result.to_dict())

st.divider()
st.subheader("Experiment History")
results = store.list_experiment_results(limit=50)
if not results:
    st.info("No experiment runs recorded yet.")
else:
    for res in results:
        with st.expander(f"{res.experiment_id} — {res.status} ({res.duration_seconds}s)"):
            st.json(res.to_dict())
            if res.logs_ref and Path(res.logs_ref).exists():
                st.code(Path(res.logs_ref).read_text(encoding="utf-8", errors="replace"))
