"""
Reviser node — reads the draft plus the critic's issue list (and anyhuman rejection note) and rewrites the report, addressing every flagged
issue. Runs for at most 2 cycles before the graph routes to the human gate regardless of remaining issues.
"""

from llm.client import MODEL_REVISER, chat
from models import ResearchState

MAX_REVISION_CYCLES = 2

REVISER_SYSTEM_PROMPT = (
    "You are a research editor. Rewrite the report below, fixing every "
    "issue listed. Keep the same Markdown structure (Executive Summary, "
    "one section per sub-question, Conclusion).\n\n"
    "Report:\n{draft}\n\n"
    "Issues to fix:\n{critique}\n\n"
    "{rejection_note}"
)

def reviser_node(state: ResearchState) -> ResearchState:
    rejection_note = state.get("rejection_note") or ""
    if rejection_note:
        rejection_note = f"Additional note from human reviewer: {rejection_note}"
    prompt = REVISER_SYSTEM_PROMPT.format(draft=state["draft"], critique=state.get("critique", "[]"), rejection_note=rejection_note)
    revised = chat(state["draft"], system=prompt, temperature=0.3, model=MODEL_REVISER, node_name="reviser")
    state["revised"] = revised
    state["draft"] = revised
    state["revisions"] = state.get("revisions", 0) + 1
    state["rejection_note"] = ""
    return state

def needs_more_revision(state: ResearchState) -> bool:
    return state.get("revisions", 0) < MAX_REVISION_CYCLES