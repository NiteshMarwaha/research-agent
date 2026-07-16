"""
Human gate node.
The compiled graph is built with interrupt_before=['human_gate'], so the graph pauses BEFORE this node runs and the draft is presented to a human.
- POST /research/{id}/approve sets state['approved']=True then resumes the graph (invoke with None), which executes this node and continues to deliver.
- POST /research/{id}/reject sets a rejection_note and routes back to the reviser instead of continuing (see graph.py routing).
"""

from models import ResearchState

def human_gate_node(state: ResearchState) -> ResearchState:
    if state.get("approved"):
        state["status"] = "done"
    else:
        state["status"] = "reviewing"
    return state