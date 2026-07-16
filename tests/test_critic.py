import json

from agents.critic import critic_node
from tests.conftest import make_state

def _bad_draft_chat(*args, **kwargs):
    return json.dumps(
        {
            "issues": [
                {"section": "Executive Summary", "issue": "Claims are unsupported by any cited source", "severity": "high"},
                {"section": "Conclusion", "issue": "Does not address the sub-question on cost", "severity": "high"},
            ],
            "overall_quality": 2,
        }
    )

def test_critic_identifies_issues_in_bad_draft(monkeypatch):
    monkeypatch.setattr("agents.critic.chat", _bad_draft_chat)

    state = make_state()
    state["sub_questions"] = ["What is the cost of running this at scale?"]
    state["draft"] = "# Report\n\nEverything is great and cheap. The end."

    result = critic_node(state)

    issues = json.loads(result["critique"])
    assert len(issues) >= 1
    assert any(issue["severity"] == "high" for issue in issues)
    assert result["status"] == "awaiting_approval"