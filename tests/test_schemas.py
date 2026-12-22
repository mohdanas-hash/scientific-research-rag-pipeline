"""Unit tests for shared integration contracts in backend/schemas.py."""

import unittest

from backend.schemas import (
    CriticReport,
    DocumentChunk,
    ExperimentRequest,
    ExperimentResult,
    Hypothesis,
    Paper,
    ResearchReport,
    ResearchState,
    RetrievedEvidence,
)


class TestSchemas(unittest.TestCase):
    def test_paper_roundtrip(self) -> None:
        paper = Paper(
            paper_id="arxiv:2401.00001",
            source="arxiv",
            title="Test Scientific Paper",
            authors=["Alice", "Bob"],
            abstract="Abstract text.",
            published_at="2024-01-01",
            doi="10.1000/xyz",
            arxiv_id="2401.00001",
            publication_status="preprint",
        )
        dumped = paper.model_dump()
        restored = Paper.model_validate(dumped)
        self.assertEqual(restored, paper)

    def test_paper_rejects_invalid_source(self) -> None:
        with self.assertRaises(ValueError):
            Paper(paper_id="x:1", source="blog", title="Bad")  # type: ignore[arg-type]

    def test_chunk_and_evidence_fields(self) -> None:
        chunk = DocumentChunk(
            chunk_id="arxiv:2401.00001:p1:c0",
            paper_id="arxiv:2401.00001",
            chunk_index=0,
            element_type="table",
            content="Metric | Value",
            page_number=2,
            section="results",
            figure_table_id="page2_table1",
        )
        self.assertEqual(chunk.to_dict()["figure_table_id"], "page2_table1")

        ev = RetrievedEvidence(
            chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            title="Test Scientific Paper",
            source="arxiv",
            publication_status="preprint",
            content=chunk.content,
            score=0.91,
            page_number=2,
            section="results",
            figure_table_id="page2_table1",
        )
        self.assertEqual(ev.page_number, 2)

    def test_person1_and_joint_contracts(self) -> None:
        hyp = Hypothesis(
            hypothesis_id="hyp-1",
            research_question="Does retrieval improve accuracy?",
            statement="RAG improves F1 over baseline.",
            rationale="Grounded context reduces hallucination.",
            supporting_paper_ids=["arxiv:2401.00001"],
            baseline="LLM-only",
            metrics=["f1", "cohens_d"],
        )
        req = ExperimentRequest(
            experiment_id="exp-1",
            hypothesis_id=hyp.hypothesis_id,
            dataset_ref="synthetic-v1",
            code_or_template_ref="backend/execution/templates/baseline_stats.py",
        )
        res = ExperimentResult(
            experiment_id=req.experiment_id,
            status="succeeded",
            metrics={"delta_mean": 0.07},
        )
        critic = CriticReport(
            experiment_id=res.experiment_id,
            verdict="pass",
            warnings=[],
        )
        report = ResearchReport(
            report_id="rep-1",
            sections={"abstract": "Summary."},
            citation_map={"[1]": "arxiv:2401.00001"},
            experiment_ids=[res.experiment_id],
        )
        state = ResearchState(
            research_id="run-1",
            topic="RAG evaluation",
            paper_ids=["arxiv:2401.00001"],
            hypothesis=hyp.to_dict(),
            experiment_request=req.to_dict(),
            experiment_result=res.to_dict(),
            critic_report=critic.to_dict(),
            research_report=report.to_dict(),
        )
        self.assertEqual(state.to_dict()["critic_report"]["verdict"], "pass")


if __name__ == "__main__":
    unittest.main()
