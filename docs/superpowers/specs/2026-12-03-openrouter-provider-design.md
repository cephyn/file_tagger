# OpenRouter Provider Design

## Intent

Add OpenRouter as a third AI provider alongside `lmstudio` and `gemini`. Use three OpenRouter models:

- **Inference (chat, RAG generation):** `openrouter/free`, a router that picks a free model per request.
- **Tag decisions:** `perplexity/pplx-decider-v1.3:free` through the alpha Decisions API.
- **Embeddings:** `nvidia/nemotron-3.5-embed-8b:free` through `/api/v1/embeddings`.

## Goals

- Select OpenRouter with the existing `ai_provider` setting.
- Store the API key encrypted in the per-user config, like the Gemini key.
- Report readiness per role, with blocked roles explained to the user.
- Keep the same provider behavior as Gemini: no silent fallback, reindex on profile change.

## Non-goals

- A generalized provider abstraction or a shared OpenAI-compatible adapter.
- Changing LM Studio or Gemini behavior.
- Image inputs or the multimodal embedding path.
- Model selection beyond the three fixed models.

## Architecture

One adapter at `src/file_tagger/adapters/openrouter/gateway.py`, mirroring the Gemini gateway's public surface: `provider`, `model_profile`, `readiness`, `embed`, `chat`, `chat_stream`, `system_one`, and `close`.

**Auth and headers.** `Authorization: Bearer <key>`. Optional `HTTP-Referer` and `X-OpenRouter-Title` headers identify the app.

**Chat.** `POST https://openrouter.ai/api/v1/chat/completions` with `model: "openrouter/free"`. Non-streaming reads `choices[0].message.content` and `usage`. Streaming reads SSE `data:` lines until `data: [DONE]`.

**Decisions (`system_one`).** `POST https://openrouter.ai/api/alpha/decisions` with `model: "perplexity/pplx-decider-v1.3:free"`, `state`, and `questions` keyed by ID. Each question carries `type` (`noul`, `choice`, `score`, or `box`), `instructions`, and `criteria`. The response `answers` object is keyed by question ID. The tagging contract uses the same `accept`, `reject`, and `review` choices as Gemini's `system_one`. A missing, refused, or malformed answer fails closed: the file is routed to review and never silently accepted.

**Embeddings.** `POST https://openrouter.ai/api/v1/embeddings` with `model: "nvidia/nemotron-3.5-embed-8b:free"` and `input`. The native size is not published, and the `:free` slug is the only one OpenRouter serves. On first use the adapter embeds a probe string with `dimensions: 768`, checks that the returned vector length is 768, and pins 768 in the embedding profile. A length mismatch is an error that blocks the embedding role. A later mismatch between the pinned size and a response is an error, and a change to the pinned size triggers reindex.

**Profile identity.** The chat profile digest is `sha256("openrouter|openrouter/free|<profile>")`, the same synthetic approach as Gemini. Per-request routing does not change it. The routed model reported in each response is logged for diagnostics only.

## Configuration

- `config.py`: add `"openrouter"` to the `ai_provider` allowed values. Add `set_openrouter_api_key`, `get_openrouter_api_key`, and `clear_openrouter_api_key`, mirroring the Gemini helpers. The key is stored encrypted via the existing `PasswordVault` path. Never commit or log the key.

## Readiness

- `domain/readiness.py`: add `openrouter` to the provider `Literal`.
- Add `OpenRouterReadinessService`, mirroring `GeminiReadinessService`. It reports:
  - **Missing key:** all roles blocked, with a message to enter a key in settings.
  - **Probe failure for embeddings:** the embedding role blocked, with the probe error.
  - **Decisions endpoint failure:** the decision role blocked, with the status code.
- `ROLE_FEATURES` mapping is unchanged: embedding serves indexing and search, decision serves tagging and RAG, and generation serves RAG and search.

## Errors and retries

- **429 and 502:** bounded exponential backoff, honoring `Retry-After` when present. After the retry budget, surface a clear error. These errors do not fall back to another provider.
- **400:** malformed request or unsupported parameter. Surface the message.
- **401:** missing or invalid key. Point the user to settings.
- **402:** insufficient credits.
- **403:** spend limit, disabled key, or blocked access.
- **404:** unknown model or no provider can serve the request.

## Cost

- `cost_estimator.py`: add an `openrouter` branch. Free-model roles estimate at $0. The estimate notes that `openrouter/free` bills at the routed model's price when a non-free model is routed.

## UI

- `ui/ai_provider_settings.py`: add an OpenRouter option to the provider selector. Add a key entry field, a clear action, and a readiness status for each role.

## Testing

Focused cases in existing test files only:

- Gateway request shape for chat, decisions, and embeddings, including headers.
- Error mapping for 400, 401, 402, 403, 404, 429, and 502, with bounded retry for 429 and 502.
- Embedding dimension probe, pin, and mismatch error.
- Decisions fail-closed behavior for missing and malformed answers.
- Encrypted key round-trip in config.
- Readiness blocks for missing key and endpoint failure.
- Cost branch returns $0 for free roles.
- `tests/test_source_audit.py` is updated only if it rejects the new adapter location.

## Risks

- The endpoints API lists no live endpoints for the decider, the embed model, or `openrouter/free`. This may be metadata lag. Live verification with a real key is required before the readiness checks are trusted.
- The Decisions API is alpha and may change shape. The adapter isolates the parsing so a change touches one function.
- The embedding dimension is only known at runtime, so the first indexing run must probe before writing vectors.

## Documentation

- `README.md`: describe OpenRouter setup, the three models, and the free-tier rate-limit behavior.
- This spec is the design record. The implementation plan follows in `writing-plans`.
