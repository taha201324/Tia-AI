"""FastAPI application entry point."""

from fastapi import Depends, FastAPI

from tia_ai import __version__
from tia_ai.config import get_settings
from tia_ai.routes.bpe_generation import router as bpe_generation_router
from tia_ai.routes.generation import router as generation_router
from tia_ai.routes.tools import router as tools_router
from tia_ai.security import require_api_key

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    description="Persian-first AI language model trained from random initialization.",
    version=__version__,
    docs_url="/docs" if settings.environment != "production" else None,
    redoc_url=None,
)
protected_dependencies = [Depends(require_api_key)]
app.include_router(generation_router, dependencies=protected_dependencies)
app.include_router(bpe_generation_router, dependencies=protected_dependencies)
app.include_router(tools_router, dependencies=protected_dependencies)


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
