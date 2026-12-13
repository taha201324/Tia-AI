"""Environment-based application settings."""

from functools import lru_cache
from typing import Literal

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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()