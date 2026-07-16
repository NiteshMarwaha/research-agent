"""Thin LLM client wrapper.
 
- chat() / embed() are the two functions every node calls.
- Both are wrapped with @traceable so LangSmith (LANGCHAIN_TRACING_V2=true)
  picks them up automatically, matching LangGraph's own auto-tracing of nodes.
- Model routing: gpt-4o-mini for planning/classification (planner, critic),
  gpt-4o only for final synthesis (writer), per the cost-optimisation plan.
"""
 
import json
import os
import re
import time
 
from langsmith import traceable
from openai import OpenAI
 
from cost.tracker import CostTracker, NodeProfile
 
MODEL_PLANNER = "gpt-4o-mini"
MODEL_RESEARCHER = "gpt-4o-mini"
MODEL_CRITIC = "gpt-4o-mini"
MODEL_WRITER = "gpt-4o"
MODEL_REVISER = "gpt-4o"
 
_client: OpenAI | None = None
 
 
def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    return _client
 
 
@traceable(name="embed_text", run_type="embedding")
def embed(text: str) -> list[float]:
    resp = _get_client().embeddings.create(
        model="text-embedding-3-small", input=[text]
    )
    return resp.data[0].embedding
 
 
@traceable(name="llm_chat", run_type="llm")
def chat(
    user_msg: str,
    system: str = "",
    temperature: float = 0.3,
    model: str = MODEL_PLANNER,
    tracker: CostTracker | None = None,
    node_name: str = "unnamed",
) -> str:
    """Call the chat model and optionally record cost/latency into a
    CostTracker's NodeProfile list."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_msg})
 
    start = time.perf_counter()
    resp = _get_client().chat.completions.create(
        model=model, messages=messages, temperature=temperature
    )
    duration_ms = int((time.perf_counter() - start) * 1000)
 
    if tracker is not None:
        usage = resp.usage
        tracker.nodes.append(
            NodeProfile(
                node=node_name,
                model=model,
                duration_ms=duration_ms,
                input_tok=usage.prompt_tokens if usage else 0,
                output_tok=usage.completion_tokens if usage else 0,
            )
        )
 
    return resp.choices[0].message.content
 
 
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_JSON_SPAN_RE = re.compile(r"[\{\[].*[\}\]]", re.DOTALL)
 
 
def parse_llm_json(text: str):
    """Parse JSON out of an LLM response, tolerating the ways models
    routinely deviate from "raw JSON only":
      - wrapped in ```json ... ``` or ``` ... ``` code fences
      - preceded/followed by stray commentary text
      - leading/trailing whitespace
 
    Raises json.JSONDecodeError (same as json.loads) if nothing parseable
    is found, so callers can handle it the same way as a direct json.loads
    call.
    """
    candidate = text.strip()
 
    # Strip a wrapping ```json fence / trailing ``` if present.
    stripped = _CODE_FENCE_RE.sub("", candidate).strip()
 
    for attempt in (stripped, candidate):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            continue
 
    # Last resort: pull out the first {...} or [...] span and try that.
    match = _JSON_SPAN_RE.search(candidate)
    if match:
        return json.loads(match.group(0))
 
    # Nothing worked — raise the original error for a clear traceback.
    return json.loads(candidate)