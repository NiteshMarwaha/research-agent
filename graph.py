"""
Graph wiring for the autonomous research agent.
Planner -> parallel Researchers -> Writer -> Critic -> Reviser -> HumanGate -> Deliver
- Critic <-> Reviser loop for up to MAX_REVISION_CYCLES before falling through to the human gate regardless of remaining issues.
- interrupt_before=['human_gate'] pauses the graph so a human can review the draft before delivery. POST /research/{id}/approve resumes it.
- Every node is wrapped so an exception routes to error_handler instead of crashing the graph or leaking a stack trace to the caller.
"""

import functools
import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agents.critic import critic_node
from agents.deliver import deliver_node
from agents.error_handler import error_handler_node
from agents.human_gate import human_gate_node
from agents.planner import planner_node
from agents.researcher import parallel_research_node
from agents.reviser import needs_more_revision, reviser_node
from agents.writer import writer_node
from models import ResearchState

logger = logging.getLogger(__name__)

def _with_error_handling(fn, is_async: bool = False):
    """
    Wrap a node so any exception sets state['error']/status='error' instead of crashing the graph run.
    """

    if is_async:
        @functools.wraps(fn)
        async def async_wrapper(state: ResearchState) -> ResearchState:
            try:
                return await fn(state)
            except Exception as e:
                logger.exception(f"Node {fn.__name__} failed")
                state["error"] = str(e)
                state["status"] = "error"
                return state
        return async_wrapper

    @functools.wraps(fn)
    def sync_wrapper(state: ResearchState) -> ResearchState:
        try:
            return fn(state)
        except Exception as e:
            logger.exception(f"Node {fn.__name__} failed")
            state["error"] = str(e)
            state["status"] = "error"
            return state
    return sync_wrapper

def _route_after(next_node: str):
    """Conditional edge factory: go to error_handler if the node set
    status='error', otherwise continue to next_node."""

    def _router(state: ResearchState) -> str:
        return "error_handler" if state.get("status") == "error" else next_node
    return _router

def _route_after_critic(state: ResearchState) -> str:
    if state.get("status") == "error":
        return "error_handler"
    if needs_more_revision(state):
        return "reviser"
    return "human_gate"

def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("planner", _with_error_handling(planner_node))
    graph.add_node("parallel_research", _with_error_handling(parallel_research_node, is_async=True))
    graph.add_node("writer", _with_error_handling(writer_node))
    graph.add_node("critic", _with_error_handling(critic_node))
    graph.add_node("reviser", _with_error_handling(reviser_node))
    graph.add_node("human_gate", human_gate_node)
    graph.add_node("deliver", deliver_node)
    graph.add_node("error_handler", error_handler_node)

    graph.set_entry_point("planner")

    graph.add_conditional_edges("planner", _route_after("parallel_research"), {"parallel_research": "parallel_research", "error_handler": "error_handler"})
    graph.add_conditional_edges("parallel_research", _route_after("writer"), {"writer": "writer", "error_handler": "error_handler"})
    graph.add_conditional_edges("writer", _route_after("critic"), {"critic": "critic", "error_handler": "error_handler"})
    graph.add_conditional_edges("critic", _route_after_critic, {"reviser": "reviser", "human_gate": "human_gate", "error_handler": "error_handler"})
    graph.add_conditional_edges("reviser", _route_after("critic"), {"critic": "critic", "error_handler": "error_handler"})

    graph.add_conditional_edges("human_gate", lambda state: "deliver" if state.get("approved") else "reviser", {"deliver": "deliver", "reviser": "reviser"})
    graph.add_edge("deliver", END)
    graph.add_edge("error_handler", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer, interrupt_before=["human_gate"])