# Architecture

Tia AI is intended to be a self-hostable, Persian-first assistant backend. The initial commit deliberately keeps the runtime small: it exposes service metadata and a health check, but no model calls or persistence yet.

## Target boundaries

```text
Clients (Tia app / web)
        |
        v
HTTP API + authentication + request validation
        |
        v
Conversation / orchestration service
        |             |              |
        v             v              v
Model adapters   Retrieval       Conversation store
        |
        v
Local or self-hosted model endpoints
```

### API layer

Owns request validation, authentication, rate limiting, and stable response schemas. Authentication and rate limiting must be implemented before exposing the service publicly.

### Model adapters

Keep provider-specific request and response handling behind a small interface. Prefer local or self-hosted endpoints first. Provider credentials belong in environment variables or a secret manager, never in source control.

### Conversation storage

Persist conversations only after defining ownership, deletion, retention, and access-control rules. Never log message bodies or credentials by default.

### Retrieval

Add retrieval as an optional component. Documents should be isolated by user or workspace, and retrieval results must not bypass access checks.

## Suggested implementation sequence

1. Define versioned chat request and response schemas.
2. Add a provider interface and a local OpenAI-compatible provider adapter.
3. Add provider timeouts, cancellation, bounded retries, and safe error mapping.
4. Add authentication and per-user authorization before public deployment.
5. Add PostgreSQL conversation persistence and migrations.
6. Add optional retrieval with strict tenant isolation.
7. Integrate the Tia Flutter and web clients.

## Security baseline

- Keep the service private until authentication and rate limiting exist.
- Validate input size and allowed model identifiers.
- Do not expose upstream provider keys to clients.
- Redact credentials and personal data from logs.
- Apply per-user authorization to conversations, files, and retrieval sources.
- Set explicit request, connection, and model timeouts.
