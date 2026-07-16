"""
Writer node — synthesises all research findings into a structured Markdown report: Executive Summary, one section per sub-question, Conclusion.
"""

from llm.client import MODEL_WRITER, chat
from models import ResearchState

WRITER_SYSTEM_PROMPT = (
    "You are a research writer. Using the research findings below, write a "
    "structured Markdown report on the topic '{topic}' with these sections: "
    "1. Executive Summary, 2. one section per sub-question (use the "
    "sub-question as the section heading), 3. Conclusion. "
    "Only use the findings provided; do not invent facts.\n\n"
    "Findings:\n{findings}"
)

def _format_findings(research_results: list[dict]) -> str:
    blocks = []
    for r in research_results:
        points = "\n".join(f"- {p}" for p in r.get("key_points", []))
        sources = ", ".join(r.get("sources", [])) or "none"
        blocks.append(f"Question: {r['question']}\n{points}\nSources: {sources}")
    return "\n\n".join(blocks)

def writer_node(state: ResearchState) -> ResearchState:
    state["status"] = "writing"
    prompt = WRITER_SYSTEM_PROMPT.format(topic=state["topic"], findings=_format_findings(state["research_results"]))
    draft = chat(state["topic"], system=prompt, temperature=0.3, model=MODEL_WRITER, node_name="writer")
    state["draft"] = draft
    return state