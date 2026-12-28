"""BPE checkpoint generation endpoint."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from tia_ai.config import get_settings
from tia_ai.language_model.bpe_runtime import BPEModelRuntime

router = APIRouter(prefix="/api/bpe", tags=["bpe-language-model"])
settings = get_settings()
_runtime = BPEModelRuntime(
    checkpoint_path=settings.bpe_checkpoint_path,
    tokenizer_path=settings.bpe_tokenizer_path,
    device=settings.model_device,
)


class BPEGenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k: int = Field(default=50, ge=1, le=8192)


class BPEGenerationResponse(BaseModel):
    completion: str
    model: str = "Tia-AI-BPE"


@router.post("/generate", response_model=BPEGenerationResponse)
def generate_bpe(request: BPEGenerationRequest) -> BPEGenerationResponse:
    """Generate with the Persian BPE checkpoint; never fall back silently."""
    try:
        completion = _runtime.generate(
            request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return BPEGenerationResponse(completion=completion)
