"""Planner node — generates 3-5 focused, non-overlapping sub-questions for
comprehensive coverage of the research topic."""

import json

from llm.client import MODEL_PLANNER, chat, parse_llm_json
from models import ResearchState

PLANNER_SYSTEM_PROMPT = (
    "You are a research planner. Given a topic, generate 3-5 specific, "
    "non-overlapping research questions covering: {topic}. "
    "Respond ONLY with a JSON list of strings, no preamble, no markdown."
)


def planner_node(state: ResearchState) -> ResearchState:
    state["status"] = "planning"
    prompt = PLANNER_SYSTEM_PROMPT.format(topic=state["topic"])
    response = chat(
        state["topic"],
        system=prompt,
        temperature=0,
        model=MODEL_PLANNER,
        node_name="planner",
    )
    sub_questions = parse_llm_json(response)
    state["sub_questions"] = sub_questions
    return state