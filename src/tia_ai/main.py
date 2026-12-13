"""FastAPI application entry point."""

from fastapi import FastAPI

from tia_ai import __version__
from tia_ai.config import get_settings
from tia_ai.routes.generation import router as generation_router

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    description="Persian-first AI language model trained from random initialization.",
    version=__version__,
    docs_url="/docs" if settings.environment != "production" else None,
    redoc_url=None,
)
app.include_router(generation_router)


@app.get("/", tags=["system"])
async def index() -> dict[str, str]:
    """Expose basic service information."""
    return {
        "service": "tia-ai",
        "name": settings.app_name,
        "version": __version__,
        "status": "from-scratch-model",
        "docs": "/docs" if settings.environment != "production" else "disabled",
    }


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Return a lightweight liveness response."""
    return {"status": "ok", "service": "tia-ai"}