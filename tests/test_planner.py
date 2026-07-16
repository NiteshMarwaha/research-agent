from agents.planner import planner_node
from tests.conftest import make_state

def test_planner_generates_3_to_5_subquestions(mock_planner_chat):
    state = make_state("Vector databases for production RAG")
    result = planner_node(state)

    assert 3 <= len(result["sub_questions"]) <= 5
    assert all(isinstance(q, str) and q.strip() for q in result["sub_questions"])

def test_planner_works_for_any_topic(mock_planner_chat):
    state = make_state("The economics of renewable energy storage")
    result = planner_node(state)

    assert 3 <= len(result["sub_questions"]) <= 5