"""
Deliver node — final step after human approval.
"""

from models import ResearchState

def deliver_node(state: ResearchState) -> ResearchState:
    state["status"] = "done"
    return state