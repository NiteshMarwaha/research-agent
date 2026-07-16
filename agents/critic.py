"""Critic node — reviews the draft and returns specific, actionable issues:
unsupported claims, missing coverage, logical gaps."""

import json

from llm.client import MODEL_CRITIC, chat, parse_llm_json
from models import ResearchState

CRITIC_PROMPT_TEMPLATE = """Review this research report critically.

Report:
{draft}

Sub-questions that should be fully answered:
{questions}

Return JSON:
{{
  "issues": [
    {{"section": "...", "issue": "...", "severity": "high|medium|low"}}
  ],
  "overall_quality": 1-10
}}"""


def critic_node(state: ResearchState) -> ResearchState:
    questions = "\n".join(f"- {q}" for q in state["sub_questions"])
    prompt = CRITIC_PROMPT_TEMPLATE.format(
        draft=state["draft"], questions=questions
    )
    response = chat(
        prompt,
        temperature=0,
        model=MODEL_CRITIC,
        node_name="critic",
    )
    result = parse_llm_json(response)
    state["critique"] = json.dumps(result["issues"])
    state["status"] = "awaiting_approval"
    return state