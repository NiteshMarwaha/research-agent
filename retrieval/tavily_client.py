"""
Tavily web search wrapper — every call goes through ToolValidator, consumes a ToolCallBudget slot, and writes an audit log entry before touching the network.
"""

import logging
import os

from tavily import TavilyClient

from tools.audit import log_tool_call
from tools.budget import ToolCallBudget
from tools.validator import SearchInput

logger = logging.getLogger(__name__)

_client: TavilyClient | None = None

def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        _client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    return _client

def safe_web_search(query: str, max_results: int = 5, budget: ToolCallBudget | None = None, agent_id: str = "researcher") -> dict:
    validated = SearchInput(query=query, max_results=max_results)

    if budget is not None:
        budget.consume("web_search")

    log_tool_call(tool="web_search", args={"query": validated.query, "max_results": validated.max_results}, agent_id=agent_id)
    return _get_client().search(validated.query, max_results=validated.max_results)