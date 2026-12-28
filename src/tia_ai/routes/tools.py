"""Optional web-search and voice endpoints for Tia AI agent clients."""

from pathlib import Path
from urllib.parse import quote

import httpx
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.responses import Response

from tia_ai.config import get_settings

router = APIRouter(prefix="/api", tags=["agent-tools"])
settings = get_settings()
MAX_AUDIO_BYTES = 15 * 1024 * 1024
ALLOWED_AUDIO_TYPES = {
    "audio/aac",
    "audio/mp4",
    "audio/mpeg",
    "audio/mpga",
    "audio/ogg",
    "audio/wav",
    "audio/webm",
    "audio/x-m4a",
    "audio/x-wav",
}
ALLOWED_AUDIO_SUFFIXES = {".aac", ".m4a", ".mp3", ".oga", ".ogg", ".wav", ".webm"}


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    max_results: int = Field(default=5, ge=1, le=8)
    include_answer: bool = False


class SearchResult(BaseModel):
    title: str
    url: str
    content: str
    score: float | None = None


class SearchResponse(BaseModel):
    query: str
    answer: str | None = None
    results: list[SearchResult]


class TranscriptionResponse(BaseModel):
    text: str
    language_code: str | None = None
    language_probability: float | None = None
    model: str


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


def _timeout() -> httpx.Timeout:
    return httpx.Timeout(settings.external_tool_timeout_seconds)


def _provider_error(service: str, error: Exception) -> HTTPException:
    if isinstance(error, httpx.TimeoutException):
        return HTTPException(status_code=504, detail=f"{service} provider timed out.")
    return HTTPException(status_code=502, detail=f"{service} provider is unavailable.")


@router.get("/tools/status")
def tools_status() -> dict[str, bool]:
    """Report feature availability without exposing credentials or local paths."""
    has_voice_key = settings.elevenlabs_api_key is not None
    return {
        "web_search": settings.web_search_api_key is not None,
        "speech_to_text": has_voice_key,
        "text_to_speech": has_voice_key and bool(settings.elevenlabs_voice_id),
    }


@router.post("/search", response_model=SearchResponse)
async def web_search(request: SearchRequest) -> SearchResponse:
    """Search the web through the configured Tavily-compatible endpoint."""
    if settings.web_search_api_key is None:
        raise HTTPException(
            status_code=503,
            detail="Web search is not configured. Set TIA_AI_WEB_SEARCH_API_KEY.",
        )

    payload = {
        "query": request.query,
        "search_depth": "basic",
        "max_results": request.max_results,
        "include_answer": request.include_answer,
        "include_raw_content": False,
        "safe_search": True,
    }
    headers = {
        "Authorization": f"Bearer {settings.web_search_api_key.get_secret_value()}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=_timeout()) as client:
            response = await client.post(
                settings.web_search_endpoint,
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException as error:
        raise _provider_error("Web search", error) from error
    except httpx.HTTPError as error:
        raise _provider_error("Web search", error) from error
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="Web search provider returned an invalid response.",
        ) from error

    results = []
    for item in data.get("results", []):
        if not isinstance(item, dict):
            continue
        results.append(
            SearchResult(
                title=str(item.get("title") or "")[:500],
                url=str(item.get("url") or "")[:2048],
                content=str(item.get("content") or "")[:4000],
                score=item.get("score"),
            )
        )

    return SearchResponse(
        query=str(data.get("query") or request.query),
        answer=(
            str(data["answer"])[:4000]
            if request.include_answer and data.get("answer")
            else None
        ),
        results=results,
    )


@router.post("/voice/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    language_code: str | None = Form(default=None),
) -> TranscriptionResponse:
    """Transcribe an uploaded audio file with the configured speech provider."""
    if settings.elevenlabs_api_key is None:
        raise HTTPException(
            status_code=503,
            detail="Speech tools are not configured. Set TIA_AI_ELEVENLABS_API_KEY.",
        )

    filename = (file.filename or "audio.bin").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_AUDIO_TYPES and suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(status_code=415, detail="Unsupported audio file type.")

    if language_code and not (
        2 <= len(language_code) <= 12
        and all(character.isalpha() or character == "-" for character in language_code)
    ):
        raise HTTPException(status_code=422, detail="Invalid language_code.")

    content = await file.read(MAX_AUDIO_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")
    if len(content) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio uploads are limited to 15 MB.")

    form_data = {"model_id": settings.speech_stt_model_id}
    if language_code:
        form_data["language_code"] = language_code
    mime_type = content_type or "application/octet-stream"
    headers = {"xi-api-key": settings.elevenlabs_api_key.get_secret_value()}
    endpoint = f"{settings.elevenlabs_api_base_url.rstrip('/')}/speech-to-text"
    try:
        async with httpx.AsyncClient(timeout=_timeout()) as client:
            response = await client.post(
                endpoint,
                headers=headers,
                data=form_data,
                files={"file": (filename, content, mime_type)},
            )
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException as error:
        raise _provider_error("Speech-to-text", error) from error
    except httpx.HTTPError as error:
        raise _provider_error("Speech-to-text", error) from error
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="Speech provider returned an invalid response.",
        ) from error

    text = data.get("text")
    if not isinstance(text, str):
        raise HTTPException(
            status_code=502,
            detail="Speech provider response did not contain a transcript.",
        )
    return TranscriptionResponse(
        text=text,
        language_code=data.get("language_code"),
        language_probability=data.get("language_probability"),
        model=settings.speech_stt_model_id,
    )


@router.post("/voice/speech")
async def synthesize_speech(request: SpeechRequest) -> Response:
    """Convert text to MP3 audio using the configured ElevenLabs voice."""
    if settings.elevenlabs_api_key is None or not settings.elevenlabs_voice_id:
        raise HTTPException(
            status_code=503,
            detail=(
                "Text-to-speech is not configured. Set "
                "TIA_AI_ELEVENLABS_API_KEY and TIA_AI_ELEVENLABS_VOICE_ID."
            ),
        )

    voice_id = quote(settings.elevenlabs_voice_id, safe="")
    endpoint = (
        f"{settings.elevenlabs_api_base_url.rstrip('/')}/text-to-speech/{voice_id}"
    )
    headers = {
        "xi-api-key": settings.elevenlabs_api_key.get_secret_value(),
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
    }
    payload = {"text": request.text, "model_id": settings.speech_tts_model_id}
    try:
        async with httpx.AsyncClient(timeout=_timeout()) as client:
            response = await client.post(
                endpoint,
                params={"output_format": "mp3_44100_128"},
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
    except httpx.TimeoutException as error:
        raise _provider_error("Text-to-speech", error) from error
    except httpx.HTTPError as error:
        raise _provider_error("Text-to-speech", error) from error

    if not response.content:
        raise HTTPException(status_code=502, detail="Speech provider returned empty audio.")
    return Response(
        content=response.content,
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'inline; filename="tia-ai-speech.mp3"',
        },
    )
