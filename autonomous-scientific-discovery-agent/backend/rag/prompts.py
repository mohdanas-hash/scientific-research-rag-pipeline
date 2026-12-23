
"""
RAG prompt templates for the Autonomous Scientific Discovery Agent.

All research outputs must be grounded in retrieved evidence.
"""

import json
from typing import Any


SYSTEM_EVIDENCE_RULES = """
You are an AI scientific research assistant.

Follow these rules strictly:
1. Use only the supplied research papers and evidence passages.
2. Never invent paper titles, authors, findings, datasets, or citations.
3. Every factual research claim must have a supporting citation.
4. Cite evidence using [paper_id:passage_id].
5. Clearly distinguish source findings from your own interpretation.
6. If evidence is insufficient, explicitly say so.
7. Never present a hypothesis as an experimentally proven result.
8. Preserve limitations and conflicting findings.
9. Do not create fake references or unsupported numerical results.
"""


def _to_json(data: Any) -> str:
    """Convert research data into readable JSON."""
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


def build_literature_review_prompt(
    paper: dict,
    evidence_passages: list[dict],
) -> str:
    """Build an evidence-grounded literature review prompt."""

    return f"""
{SYSTEM_EVIDENCE_RULES}

TASK:
Analyze the supplied research paper and produce a structured
literature review.

SOURCE PAPER:
{_to_json(paper)}

RETRIEVED EVIDENCE:
{_to_json(evidence_passages)}

Extract:
- research_question
- methods
- dataset
- findings
- limitations
- evidence

IMPORTANT:
- Use the exact paper_id from the source.
- Findings must be supported by the supplied evidence.
- Every evidence passage must retain its original paper_id
  and passage_id.
- Do not invent missing information.
- If a field is unavailable, state "Not reported".
- Return structured JSON only.
"""


def build_hypothesis_prompt(
    research_question: str,
    literature_notes: list[dict],
) -> str:
    """Build a prompt for generating testable hypotheses."""

    return f"""
{SYSTEM_EVIDENCE_RULES}

TASK:
Generate a scientifically testable hypothesis using the
provided literature notes.

RESEARCH QUESTION:
{research_question}

LITERATURE NOTES:
{_to_json(literature_notes)}

The output must include:
- hypothesis_id
- research_question
- statement
- rationale
- independent_variables
- dependent_variable
- control_variables
- methodology
- baseline
- evaluation_metrics
- supporting_paper_ids
- evidence
- status

RULES:
- Identify a research gap from the supplied literature.
- Make the hypothesis specific and testable.
- Include measurable independent and dependent variables.
- Specify a practical experimental methodology.
- Include a baseline for comparison.
- Select suitable evaluation metrics.
- Cite exact supporting paper_id and passage_id values.
- Do not fabricate supporting evidence.
- Set status to "draft".
- Return structured JSON only.
"""


def build_rag_answer_prompt(
    research_question: str,
    retrieved_context: str,
) -> str:
    """Build a citation-grounded research question prompt."""

    return f"""
{SYSTEM_EVIDENCE_RULES}

RESEARCH QUESTION:
{research_question}

RETRIEVED RESEARCH CONTEXT:
{retrieved_context}

TASK:
Answer the research question using only the retrieved context.

RESPONSE REQUIREMENTS:
1. Provide a direct answer.
2. Explain the evidence supporting the answer.
3. Include citations in [paper_id:passage_id] format.
4. Mention contradictory or conflicting evidence.
5. Identify limitations in the available evidence.
6. Explicitly state when the evidence is insufficient.

Never create citations that are absent from the context.
"""


def build_synthesis_prompt(
    research_question: str,
    literature_notes: list[dict],
    hypotheses: list[dict],
    experiment_results: list[dict],
    critic_reports: list[dict],
) -> str:
    """Build a prompt for synthesizing verified research outputs."""

    return f"""
{SYSTEM_EVIDENCE_RULES}

TASK:
Prepare a scientific research report using the supplied
literature, hypotheses, experiment results and critic reports.

RESEARCH QUESTION:
{research_question}

LITERATURE NOTES:
{_to_json(literature_notes)}

HYPOTHESES:
{_to_json(hypotheses)}

EXPERIMENT RESULTS:
{_to_json(experiment_results)}

CRITIC REPORTS:
{_to_json(critic_reports)}

REPORT STRUCTURE:
1. Abstract
2. Introduction
3. Related Work
4. Research Hypothesis
5. Methodology
6. Results
7. Discussion
8. Limitations
9. Conclusion
10. References

STRICT RULES:
- Use only supplied research information.
- Include only experiment results that were actually produced.
- Do not describe failed or unrun experiments as completed.
- Respect critic decisions and warnings.
- Do not claim a hypothesis is proven without valid results.
- Preserve paper IDs and evidence passage IDs.
- Mark missing information as "Not available".
- Do not fabricate references, metrics or statistical findings.

Return a structured research report.
"""
