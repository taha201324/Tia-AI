"""Environment-based application settings."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from TIA_AI_* variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="TIA_AI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Tia AI"
    environment: Literal["development", "test", "production"] = "development"
    api_prefix: str = "/api"
    checkpoint_path: str = "checkpoints/latest.pt"
    model_device: Literal["auto", "cpu", "cuda"] = "auto"

    # BPE checkpoint produced by the Persian 30M Colab pipeline.
    bpe_checkpoint_path: str = "checkpoints/bpe/best.pt"
    bpe_tokenizer_path: str = "tokenizer/tokenizer.json"

    # New API routes require this key in production and whenever it is configured.
    api_key: SecretStr | None = None

    # Optional external tools. Keys remain on the Tia-AI server.
    web_search_api_key: SecretStr | None = None
    web_search_endpoint: str = "https://api.tavily.com/search"
    elevenlabs_api_key: SecretStr | None = None
    elevenlabs_voice_id: str | None = None
    elevenlabs_api_base_url: str = "https://api.elevenlabs.io/v1"
    speech_stt_model_id: str = "scribe_v3"
    speech_tts_model_id: str = "eleven_multilingual_v2"
    external_tool_timeout_seconds: float = 45.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
