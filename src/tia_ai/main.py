"""FastAPI application entry point."""

from fastapi import FastAPI

from tia_ai import __version__
from tia_ai.config import get_settings

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    description="Persian-first AI foundation for the Tia ecosystem.",
    version=__version__,
    docs_url="/docs" if settings.environment != "production" else None,
    redoc_url=None,
)


@app.get("/", tags=["system"])
async def index() -> dict[str, str]:
    """Expose basic service information."""

    return {
        "service": "tia-ai",
        "name": settings.app_name,
        "version": __version__,
        "status": "foundation",
        "docs": "/docs" if settings.environment != "production" else "disabled",
    }


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Return a lightweight liveness response."""

    return {"status": "ok", "service": "tia-ai"}
