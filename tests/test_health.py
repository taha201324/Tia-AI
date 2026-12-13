from fastapi.testclient import TestClient

from tia_ai.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "tia-ai"}


def test_root_endpoint_identifies_service() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["service"] == "tia-ai"
    assert response.json()["name"] == "Tia AI"
