# Tia-AI API and agent tools

This document covers the optional HTTP integrations added alongside the original from-scratch model. The integrations do not alter model weights or automatically make the base model instruction-tuned.

## Start the API

Install the regular project dependencies and the optional BPE tokenizer package:

- pip install -e ".[dev,bpe]"

Configure .env using .env.example, then run:

- uvicorn tia_ai.main:app --host 127.0.0.1 --port 8000

Keep the server bound to localhost for local use. Production deployments must configure TIA_AI_API_KEY and should additionally use HTTPS, rate limiting, and network controls.

## BPE model inference

The Colab BPE training pipeline stores a checkpoint and tokenizer separately. Copy them to the host or mount their storage, then configure:

- TIA_AI_BPE_CHECKPOINT with the path to best.pt or latest.pt.
- TIA_AI_BPE_TOKENIZER with the path to the matching tokenizer.json.
- TIA_AI_MODEL_DEVICE as auto, cpu, or cuda.

Call POST /api/bpe/generate with JSON fields prompt, max_new_tokens, temperature, and top_k. The endpoint loads the BPE model lazily, caches it, and reloads it if either file changes. It returns only the continuation. A missing checkpoint or tokenizer results in HTTP 503; it never silently switches to the byte-tokenizer model.

The original POST /api/generate endpoint remains available for the byte-tokenizer model.

## API authentication

Set TIA_AI_API_KEY to a long random secret. Clients send it as the X-API-Key header on /api/* requests. When running in production, API routes return HTTP 503 until this key is configured. In development and test modes, authentication is optional unless a key is set.

## Web search

Set TIA_AI_WEB_SEARCH_API_KEY. The default adapter uses the Tavily Search API endpoint, configurable with TIA_AI_WEB_SEARCH_ENDPOINT. POST /api/search accepts:

- query: search phrase, 2–1000 characters.
- max_results: 1–8, default 5.
- include_answer: whether to include Tavily's generated answer, default false.

The response returns source titles, URLs, snippets, and optional answer text. Cite source URLs when using results in an agent response. Search results are external, untrusted content. This integration does not browse arbitrary links on behalf of the user.

## Speech input and output

Set TIA_AI_ELEVENLABS_API_KEY to enable voice endpoints. To enable synthesis, also set TIA_AI_ELEVENLABS_VOICE_ID. The API base URL and model IDs are configurable with the matching settings in .env.example.

- POST /api/voice/transcribe: multipart audio upload with a 15 MB limit; optional language_code. Returns recognized text and language metadata.
- POST /api/voice/speech: JSON body with text (up to 4,000 characters); returns MP3 audio.

Voice requests are sent to the configured provider and may incur provider usage charges. Uploaded audio is not stored by this API, but the provider receives it for transcription. Check the provider's privacy and retention terms before enabling this feature for sensitive recordings.

## Tool status

GET /api/tools/status reports only boolean enablement flags. It does not expose secrets, voice IDs, local paths, or provider responses.

## Agent skill

The portable agent instructions are in skills/tia-ai/SKILL.md. The skill explains the endpoints, status checks, authentication header, and source-handling rules. It is an instruction package for compatible agents, not a hosted agent or an MCP server.
