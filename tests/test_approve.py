from fastapi.testclient import TestClient

import main as main_module

def test_approve_endpoint_changes_status_to_done(mock_full_pipeline_chat):
    client = TestClient(main_module.app)
    start_resp = client.post("/research", json={"topic": "Vector databases for production RAG"})
    assert start_resp.status_code == 200
    job_id = start_resp.json()["job_id"]

    # The background job runs the graph up to the human_gate interrupt (awaiting_approval) as part of the request lifecycle above.
    state = client.get(f"/research/{job_id}").json()
    assert state["status"] == "awaiting_approval"

    approve_resp = client.post(f"/research/{job_id}/approve")
    assert approve_resp.status_code == 200

    final_state = client.get(f"/research/{job_id}").json()
    assert final_state["status"] == "done"