from fastapi.testclient import TestClient

from tia_ai.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_generate_requires_a_trained_checkpoint():
    response = client.post("/api/generate", json={"prompt": "سلام"})
    assert response.status_code == 503
    assert "Train Tia AI first" in response.json()["detail"]
