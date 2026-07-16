"""FastAPI surface for the autonomous research agent.

POST /research               — start a new research job
GET  /research/{id}          — fetch current job state
POST /research/{id}/approve  — approve the draft, resume graph past human_gate
POST /research/{id}/reject   — reject the draft, resume graph back into reviser
GET  /research/{id}/stream   — SSE stream of status updates
"""

from dotenv import load_dotenv

# Must run before any other project import touches os.environ (llm/client.py, retrieval/*, etc. all read API keys lazily on first call, but loading here, first, guarantees they're present no matter which module runs first).
load_dotenv()

import asyncio
import json
import logging
import os
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from graph import build_graph
from models import ResearchState

logger = logging.getLogger(__name__)

for _required_env_var in ("OPENAI_API_KEY", "TAVILY_API_KEY"):
    if not os.environ.get(_required_env_var):
        logger.warning(
            f"{_required_env_var} is not set. Requests will start but every job "
            f"will fail at the node that needs it. Check that a .env file exists "
            f"in the directory you launched uvicorn from, and that it defines "
            f"{_required_env_var}."
        )

app = FastAPI(title="Autonomous Research Agent")

jobs: dict[str, ResearchState] = {}

research_graph = build_graph()

class ResearchRequest(BaseModel):
    topic: str

class RejectRequest(BaseModel):
    note: str = ""

def _new_state(topic: str, job_id: str) -> ResearchState:
    return ResearchState(
        topic=topic,
        sub_questions=[],
        research_results=[],
        draft="",
        critique="",
        revised="",
        approved=False,
        job_id=job_id,
        status="planning",
        revisions=0,
        rejection_note="",
        error=""
    )

async def _run_job(job_id: str, state: ResearchState) -> None:
    config = {"configurable": {"thread_id": job_id}}
    result = await research_graph.ainvoke(state, config=config)
    jobs[job_id] = result

@app.post("/research")
async def start_research(req: ResearchRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    state = _new_state(req.topic, job_id)
    jobs[job_id] = state
    background_tasks.add_task(_run_job, job_id, state)
    return {"job_id": job_id, "status": state["status"]}

@app.get("/research/{job_id}")
async def get_research(job_id: str):
    state = jobs.get(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found")
    return state

@app.post("/research/{job_id}/approve")
async def approve_research(job_id: str, background_tasks: BackgroundTasks):
    state = jobs.get(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found")

    config = {"configurable": {"thread_id": job_id}}
    research_graph.update_state(config, {"approved": True})

    async def _resume():
        result = await research_graph.ainvoke(None, config=config)
        jobs[job_id] = result

    background_tasks.add_task(_resume)
    return {"job_id": job_id, "status": "resuming"}

@app.post("/research/{job_id}/reject")
async def reject_research(job_id: str, req: RejectRequest, background_tasks: BackgroundTasks):
    state = jobs.get(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found")

    config = {"configurable": {"thread_id": job_id}}
    research_graph.update_state(config, {"approved": False, "rejection_note": req.note})

    async def _resume():
        result = await research_graph.ainvoke(None, config=config)
        jobs[job_id] = result

    background_tasks.add_task(_resume)
    return {"job_id": job_id, "status": "resuming"}

@app.get("/research/{job_id}/stream")
async def stream_status(job_id: str):
    async def generate():
        last = None
        while True:
            state = jobs.get(job_id)
            if not state:
                yield {"event": "error", "data": "Job not found"}
                break
            if state["status"] != last:
                yield {"event": "status", "data": json.dumps({"status": state["status"], "job_id": job_id})}
                last = state["status"]
            if state["status"] in {"done", "error"}:
                break
            await asyncio.sleep(1)
    return EventSourceResponse(generate())