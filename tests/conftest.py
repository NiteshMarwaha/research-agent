"""
Shared fixtures — mock every LLM/tool call so the test suite runs without real API keys, network access, or a live Qdrant/Tavily instance.
"""

import json
import pytest

from models import ResearchState

def make_state(topic: str = "Vector databases for production RAG") -> ResearchState:
    return ResearchState(topic=topic, sub_questions=[], research_results=[], draft="", critique="", revised="", approved=False, job_id="test-job", status="planning", revisions=0, rejection_note="", error="")

@pytest.fixture
def mock_planner_chat(monkeypatch):
    def _fake_chat(*args, **kwargs):
        return json.dumps(
            [
                "What are the leading vector database options for production RAG?",
                "How do vector databases handle scaling and sharding?",
                "What indexing algorithms (HNSW, IVF) are commonly used?",
                "How is cost typically managed at production scale?",
            ]
        )
    monkeypatch.setattr("agents.planner.chat", _fake_chat)
    return _fake_chat

@pytest.fixture
def mock_full_pipeline_chat(monkeypatch):
    """
    Mocks chat() for every node so a full graph run is fast and offline.
    """
    def _planner_chat(*args, **kwargs):
        return json.dumps(
            [
                "What are the leading vector database options?",
                "How do vector databases scale?",
                "What indexing algorithms are used?",
            ]
        )

    def _researcher_chat(*args, **kwargs):
        return json.dumps({"key_points": ["Point A", "Point B", "Point C"]})

    def _writer_chat(*args, **kwargs):
        return "# Research Report\n\n## Executive Summary\n...\n\n## Conclusion\n..."

    def _critic_chat(*args, **kwargs):
        return json.dumps(
            {
                "issues": [{"section": "Executive Summary", "issue": "Missing supporting citation", "severity": "medium"}],
                "overall_quality": 7,
            }
        )

    def _reviser_chat(*args, **kwargs):
        return "# Research Report (Revised)\n\n## Executive Summary\n...\n\n## Conclusion\n..."

    def _fake_search(*args, **kwargs):
        return {"results": []}

    def _fake_retrieve(self, query):
        return []

    monkeypatch.setattr("agents.planner.chat", _planner_chat)
    monkeypatch.setattr("agents.researcher.chat", _researcher_chat)
    monkeypatch.setattr("agents.researcher.safe_web_search", _fake_search)
    monkeypatch.setattr("retrieval.qdrant_client.AdvancedRetriever.retrieve", _fake_retrieve)
    monkeypatch.setattr("agents.writer.chat", _writer_chat)
    monkeypatch.setattr("agents.critic.chat", _critic_chat)
    monkeypatch.setattr("agents.reviser.chat", _reviser_chat)