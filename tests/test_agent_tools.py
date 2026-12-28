from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from tia_ai.config import get_settings
from tia_ai.language_model.bpe_runtime import BPEModelRuntime
from tia_ai.main import app
from tia_ai.routes import bpe_generation

client = TestClient(app)


def test_api_rejects_an_invalid_configured_key(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "environment", "test")
    monkeypatch.setattr(settings, "api_key", SecretStr("expected-secret"))

    response = client.post("/api/search", json={"query": "آزمایش هوش مصنوعی"})
    assert response.status_code == 401


def test_search_reports_missing_provider_configuration(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "environment", "development")
    monkeypatch.setattr(settings, "api_key", None)
    monkeypatch.setattr(settings, "web_search_api_key", None)

    response = client.post("/api/search", json={"query": "آزمایش هوش مصنوعی"})
    assert response.status_code == 503
    assert "TIA_AI_WEB_SEARCH_API_KEY" in response.json()["detail"]


def test_voice_reports_missing_provider_configuration(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "environment", "development")
    monkeypatch.setattr(settings, "api_key", None)
    monkeypatch.setattr(settings, "elevenlabs_api_key", None)

    response = client.post(
        "/api/voice/transcribe",
        files={"file": ("sample.wav", b"sample", "audio/wav")},
    )
    assert response.status_code == 503


def test_bpe_generation_does_not_fall_back_to_the_byte_model(monkeypatch, tmp_path):
    settings = get_settings()
    monkeypatch.setattr(settings, "environment", "development")
    monkeypatch.setattr(settings, "api_key", None)
    monkeypatch.setattr(
        bpe_generation,
        "_runtime",
        BPEModelRuntime(
            checkpoint_path=Path(tmp_path) / "missing.pt",
            tokenizer_path=Path(tmp_path) / "tokenizer.json",
            device="cpu",
        ),
    )

    response = client.post(
        "/api/bpe/generate",
        json={"prompt": "سلام"},
    )
    assert response.status_code == 503
    assert "checkpoint not found" in response.json()["detail"]


def test_tool_status_does_not_expose_provider_keys(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "environment", "development")
    monkeypatch.setattr(settings, "api_key", None)
    monkeypatch.setattr(settings, "web_search_api_key", None)
    monkeypatch.setattr(settings, "elevenlabs_api_key", None)
    monkeypatch.setattr(settings, "elevenlabs_voice_id", None)

    response = client.get("/api/tools/status")
    assert response.status_code == 200
    assert response.json() == {
        "web_search": False,
        "speech_to_text": False,
        "text_to_speech": False,
    }
    assert "api_key" not in response.text.lower()
