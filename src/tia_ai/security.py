"""Authentication helpers for API routes."""

import secrets

from fastapi import Header, HTTPException

from tia_ai.config import get_settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Require the configured API key; production refuses an unprotected API."""
    settings = get_settings()
    expected = settings.api_key

    if expected is None:
        if settings.environment == "production":
            raise HTTPException(
                status_code=503,
                detail="API authentication is not configured. Set TIA_AI_API_KEY.",
            )
        return

    if not x_api_key or not secrets.compare_digest(
        x_api_key, expected.get_secret_value()
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid X-API-Key header is required.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
