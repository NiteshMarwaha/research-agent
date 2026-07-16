"""Researcher node — one Researcher per sub-question, each searching
Qdrant and Tavily simultaneously. asyncio.gather across all researchers
means total research time is bounded by the slowest researcher, not the
sum of all of them."""

import asyncio

from llm.client import MODEL_RESEARCHER, chat, parse_llm_json
from models import ResearchState
from retrieval.qdrant_client import AdvancedRetriever
from retrieval.tavily_client import safe_web_search
from tools.budget import ToolCallBudget

RESEARCH_SYSTEM_PROMPT = (
    "Answer with 3-5 bullet point key findings for the question below, "
    "using only the provided context. Respond ONLY with a JSON object: "
    '{{"key_points": ["...", "..."]}}\n\nContext:\n{context}'
)


async def research_one(
    question: str,
    retriever: AdvancedRetriever,
    budget: ToolCallBudget | None = None,
) -> dict:
    # Qdrant and Tavily fire in parallel
    qdrant_docs, web_res = await asyncio.gather(
        asyncio.to_thread(retriever.retrieve, question),
        asyncio.to_thread(safe_web_search, question, 3, budget),
    )

    context = "\n".join(d["text"] for d in qdrant_docs)
    web_results = web_res.get("results", [])[:3]
    context += "\n".join(r.get("content", "") for r in web_results)

    response = await asyncio.to_thread(
        chat,
        question,
        RESEARCH_SYSTEM_PROMPT.format(context=context),
        0,
        MODEL_RESEARCHER,
        None,
        "researcher",
    )
    parsed = parse_llm_json(response)

    sources = [r.get("url", "") for r in web_results if r.get("url")]

    return {
        "question": question,
        "key_points": parsed.get("key_points", []),
        "sources": sources,
    }


async def parallel_research_node(
    state: ResearchState,
    retriever: AdvancedRetriever | None = None,
    budget: ToolCallBudget | None = None,
) -> ResearchState:
    state["status"] = "researching"
    retriever = retriever or AdvancedRetriever()

    results = await asyncio.gather(
        *[research_one(q, retriever, budget) for q in state["sub_questions"]]
    )
    state["research_results"] = list(results)
    return state