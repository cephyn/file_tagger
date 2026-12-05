# LM Studio Local Provider Design

## Intent

Replace Ollama as File Tagger's local AI provider with LM Studio. Users must be
able to select an installed LM Studio model independently for inference,
decision, and embedding. Decisions must use LM Studio's Jev-compatible System
One API rather than prompting a general chat model to imitate a decision model.
Because LM Studio now exposes that endpoint directly, no separate Jev wrapper or
wrapper service is needed.

## Goals

- Make `lmstudio` the default local provider.
- Keep Gemini as an explicit optional cloud provider.
- Discover downloaded LM Studio LLM, embedding, and decision models locally.
- Let the user select one installed model for each role:
  - inference/generation
  - decision
  - embedding
- Use LM Studio's OpenAI-compatible `/v1/chat/completions` API for structured
  inference.
- Use LM Studio's OpenAI-compatible `/v1/embeddings` API for embeddings.
- Use LM Studio's Jev-compatible `POST /v1/systemone` endpoint for decisions.
- Persist the local base URL, optional API token, and selected role models.
- Preserve embedding-profile invalidation and reindexing when a model selection
  changes.
- Remove the Ollama runtime dependency and Ollama-specific setup from the
  application.

## Non-goals

- Automatically downloading or installing models.
- Sending a model download or load command on behalf of the user.
- Falling back from an unavailable decision model to chat-model structured
  output.
- Supporting remote or non-loopback LM Studio servers.
- Removing the existing Gemini provider.
- Introducing a generalized plugin system for future providers.
- Creating a separate Jev wrapper, proxy, or standalone decision API server.

## Anti-goals

- Treating an LLM as a native decision model when no local decision model is
  available.
- Building the Jev contract through free-form chat prompts, self-consistency
  voting, or probabilistic retries.
- Mixing embedding vectors from different model identities.
- Silently substituting a different locally installed model for a user
  selection.
- Logging or displaying a configured LM Studio API token or Gemini API key.
- Reusing Ollama model override IDs as LM Studio model IDs.

## Constraints

- Windows 10 22H2 or Windows 11 and Python 3.13 or newer.
- LM Studio 0.4.0 or newer with its local API server started.
- Default LM Studio base URL: `http://127.0.0.1:1234`.
- The base URL must use HTTP and resolve only to `localhost` or a loopback IP.
- LM Studio authentication is optional; a configured bearer token is stored in
  the encrypted per-user configuration.
- User-facing model labels must say `Inference`, while existing internal
  `generation` names may remain where changing them would add churn without
  changing behavior.
- Model discovery must use the LM Studio model `key` as the selectable and
  request model identifier.
- LM Studio model metadata, not a hard-coded model list, determines role
  compatibility.
- The existing role contracts for embedding, generation, and decision services
  remain provider-neutral.
- Decision models are available only to the decision role and must use
  `/v1/systemone`. LM Studio's Jev-compatible endpoint requires the selected
  decision model to be loaded, so a downloaded-but-not-loaded decision model is
  selectable but readiness remains blocked with a manual load instruction.
- Embedding profiles support only 256, 512, or 768 dimensions.
- Changing the selected embedding model or profile queues affected files for
  reindexing before semantic search uses the new vectors.
- No application-managed model download, and no automatic Ollama migration.

## Approaches Considered

1. **Keep Ollama and add LM Studio as a third provider.**
   This minimizes migration risk but leaves two overlapping local runtimes and
   does not fulfill the requested provider replacement.
2. **Use LM Studio's OpenAI-compatible chat endpoint for all three roles.**
   This would work for inference and embeddings, but would erase the native
   decision-model distinction and require the wrapper to imitate Jev semantics
   through prompts.
3. **Replace Ollama with LM Studio's role-specific APIs (approved).**
   This uses downloaded-model metadata for selection, `/v1/chat/completions`
   for structured inference and streaming, `/v1/embeddings` for vectors, and
   `/v1/systemone` for typed decisions. It preserves provider-neutral
   application services while removing Ollama-specific behavior.

## Architecture

The local adapter will live in `adapters/lmstudio/` and expose the same
asynchronous operations already consumed by application services:

- `list_models()`
- `model_profile(role, model)`
- `embed(...)`
- `chat(...)`
- `chat_stream(...)`
- `system_one(...)`
- `close()`

`LMStudioGateway` will use `httpx.AsyncClient` directly and require a validated
loopback base URL. It will send a bearer token only when one is configured.
Transport, timeout, malformed-response, model-missing, model-incompatible, and
structured-output failures will map to provider-neutral or LM Studio-specific
domain errors without echoing request bodies or credentials.

Discovery will call `GET /api/v1/models` and preserve at least:

- `key`
- `display_name`
- `type` (`llm`, `embedding`, or `decision`)
- `size_bytes`
- `max_context_length`
- `quantization`
- `capabilities`
- `loaded_instances`

Role compatibility is:

- `inference/generation`: model type `llm`
- `decision`: model type `decision`
- `embedding`: model type `embedding`

Readiness reports carry both selected `profiles` and an `available_models`
catalog of `LocalModelChoice` records. The UI and runtime use the catalog to
validate per-role choices without probing every downloaded model. Each catalog
record contains the role, model key, display name, and whether an instance is
already loaded.

Profile identity will be deterministic. A profile digest will hash the model
type, key, quantization, file size, format/variant metadata, and embedding
dimensions when known. This digest is intentionally sensitive to local model
identity changes because it drives cache and vector-index compatibility.

Embedding dimensions are not assumed from an arbitrary local model name. LM
Studio readiness will call the selected embedding model once during profile
construction, validate every returned value as numeric, and require a single
vector dimension of 256, 512, or 768. The resulting dimension and digest become
the embedding profile.

The decision boundary is a direct method on the existing gateway:

```text
LMStudioGateway.system_one(...)
    -> POST /v1/systemone
       {"model": ..., "state": ..., "questions": ...}
    -> validated answers mapping
    -> existing TagDecision parsing
```

`LMStudioGateway.system_one()` calls the native endpoint and returns its
`answers`-bearing JSON mapping to the existing decision parser. The existing
parser remains responsible for validating Jev question types `noul`, `choice`,
and `score` plus probability, confidence, legend, and selected-choice data. The
request must not include `messages`, temperature, token limits, a stream flag,
or a chat JSON schema. Invalid HTTP or JSON envelopes fail as structured-output
errors; no separate wrapper types or service are introduced.

Readiness will be partial by role. An unavailable LM Studio server blocks all
roles. A catalog with no compatible model for one role blocks only features
owned by that role. The report will therefore allow, for example, inference and
embedding to be ready while tagging is blocked because no decision model is
installed or loaded. File Tagger does not issue the LM Studio model-load API;
the user loads decision models from LM Studio.

`ModernRuntime` will select LM Studio or Gemini for each role, publish a
provider-specific readiness report, and rebuild indexing, tagging, and RAG
gateways after provider or model changes. Existing cache and vector-index
generation guards remain in force.

Existing Ollama selections are not migrated into LM Studio model IDs. Existing
encrypted `ai_provider="ollama"` is normalized to `lmstudio`. A first-run or
post-migration LM Studio selection chooses a deterministically sorted compatible
model for each role only when the role has choices and no saved selection exists;
the user remains free to change it in Settings. If there are no compatible
models, the role is blocked and no cross-role or chat-model fallback occurs.

## Configuration

The encrypted configuration will use:

- `ai_provider = "lmstudio"` by default, with `gemini` as the other value
- `lmstudio_base_url = "http://127.0.0.1:1234"`
- `lmstudio_api_token = null`
- role selections for LM Studio:
  - `lmstudio_models.inference`
  - `lmstudio_models.decision`
  - `lmstudio_models.embedding`

The public configuration helpers translate the internal `generation` role to
the persisted `inference` key. This keeps the existing application interfaces
stable while making the stored user configuration match the Settings label.

The existing `ollama-models.json` file is legacy-only and is not used to seed LM
Studio selections. It may remain untouched in the user's configuration
directory.

## Settings

The provider settings dialog will show:

- provider selector: `LM Studio` or `Gemini`
- LM Studio base URL
- optional masked LM Studio API token
- LM Studio reachability status and catalog summary
- independent selectors for `Inference`, `Decision`, and `Embedding`
- no-model-state copy that tells the user which role is unavailable
- existing Gemini key and readiness controls when Gemini is selected

Changing a selection saves only after validation against the most recent local
catalog. Refresh rediscoveries update the selectors without silently replacing a
saved selection; missing saved models produce a clear blocked-role instruction.

## Error Handling

Add LM Studio-specific errors for:

- unavailable server
- timeout
- authentication
- malformed or incomplete API response

Existing model and structured-output errors remain reusable. Error messages must
name the failed role or operation, but must not include token values, `Authorization`
headers, raw request bodies, or API response bodies that may contain state text.

## Tests

The plan must pin:

- local loopback URL validation and rejection of credentials, paths, remote hosts,
  invalid ports, and non-HTTP schemes
- model catalog parsing for LLM, embedding, and decision types
- independent model selection persistence for all three roles
- inference requests, image-capable messages, and SSE streaming
- structured inference requests that use `response_format.json_schema`
- embedding batches, numeric vectors, exact dimensions, and no truncation
- Jev `noul`, `choice`, and `score` response parsing
- no chat fallback for decision requests
- role-specific partial readiness
- provider/model switching and gateway cleanup
- embedding-profile changes queuing reindexing
- migration of legacy provider `ollama` to local provider `lmstudio`
- settings UI behavior for local catalog refresh, token masking, and role choices
- removal of the runtime `ollama` dependency and obsolete Ollama source audit
  expectations

## Documentation

Update `README.md`, setup copy, dependency policy, and packaging tests to:

- require a running LM Studio 0.4.0+ API server
- explain the independently selectable Inference, Decision, and Embedding
  models
- explain that File Tagger calls the native Jev-compatible decision endpoint
  directly and does not run a separate wrapper
- state that no models are downloaded automatically
- explain optional local API-token authentication
- explain that embedding changes require reindexing

