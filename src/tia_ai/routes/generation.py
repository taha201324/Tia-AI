"""Text generation endpoint backed by a locally trained TiaGPT checkpoint."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from tia_ai.config import get_settings
from tia_ai.language_model.runtime import ModelRuntime

router = APIRouter(prefix="/api", tags=["language-model"])
settings = get_settings()
_runtime = ModelRuntime(
    checkpoint_path=settings.checkpoint_path,
    device=settings.model_device,
)


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k: int = Field(default=40, ge=1, le=259)


class GenerationResponse(BaseModel):
    completion: str
    model: str = "TiaGPT"


@router.post("/generate", response_model=GenerationResponse)
def generate(request: GenerationRequest) -> GenerationResponse:
    """Generate text using the local checkpoint; returns 503 until one is trained."""
    try:
        completion = _runtime.generate(
            request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return GenerationResponse(completion=completion)
