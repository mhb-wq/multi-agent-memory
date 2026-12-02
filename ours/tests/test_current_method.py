import pytest

from ours_memory.models import ValidationError

pytest_plugins = ["current_fixture"]


def test_current_api_binds_identity_and_rejects_forged_requests(env, monkeypatch):
    from fastapi.testclient import TestClient

    from ours_memory.api_v2 import create_app

    memory, _, _, _ = env
    token = "current-test-token-at-least-24-characters"
    monkeypatch.setenv("CURRENT_TEST_TOKEN", token)
    identity = {"principal_id": "marcus", "agent_id": "clinical", "space_id": "care",
                "token_env": "CURRENT_TEST_TOKEN"}
    client = TestClient(create_app(memory, [identity]))
    payload = {"task_id": "case", "subject_ids": ["marcus"], "query": "q"}
    assert client.post("/read", json=payload).status_code == 403
    assert client.post("/read", headers={"Authorization": "Bearer " + token},
                       json={**payload, "principal_id": "patel"}).status_code == 422
    with pytest.raises(ValidationError):
        create_app(memory, [identity, identity])
