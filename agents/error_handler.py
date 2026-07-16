"""
Error handler node — every critical node can route here on exception. Logs the error, sets status='error', and produces a user-friendly message
instead of ever surfacing a raw stack trace.
"""

import logging

from models import ResearchState

logger = logging.getLogger(__name__)

def error_handler_node(state: ResearchState) -> ResearchState:
    error_message = state.get("error", "An unexpected error occurred.")
    logger.error(f"Job {state.get('job_id')} failed: {error_message}")
    state["status"] = "error"
    state["error"] = "Something went wrong while processing your research request. Please try again in a few minutes."
    return state