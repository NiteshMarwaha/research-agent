"""
Shared state definition for the autonomous research agent graph.
"""
from typing import TypedDict

class ResearchState(TypedDict):
    topic: str
    sub_questions: list[str]
    research_results: list[dict]
    draft: str
    critique: str
    revised: str
    approved: bool
    job_id: str
    status: str
    # status: planning|researching|writing|reviewing|awaiting_approval|done|error
    revisions: int
    rejection_note: str
    error: str