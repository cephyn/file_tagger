from typing import Any


class FileTaggerError(Exception):
    """Base class for externally visible application failures."""


class NotIndexedError(FileTaggerError):
    """Raised when an operation requires an indexed file."""


class OllamaUnavailableError(FileTaggerError):
    """Raised when the required local Ollama server is unavailable."""


class OllamaTimeoutError(OllamaUnavailableError):
    """Raised when a local Ollama operation exceeds its timeout."""


class LMStudioUnavailableError(FileTaggerError):
    """Raised when LM Studio is unavailable."""


class LMStudioTimeoutError(LMStudioUnavailableError):
    """Raised when an LM Studio operation exceeds its timeout."""


class LMStudioAuthenticationError(FileTaggerError):
    """Raised when LM Studio authentication fails."""


class RemoteOllamaHostError(FileTaggerError):
    """Raised when Ollama is configured with a non-loopback origin."""


class GeminiUnavailableError(FileTaggerError):
    """Raised when Gemini provider operations are unavailable."""


class GeminiTimeoutError(GeminiUnavailableError):
    """Raised when a Gemini operation exceeds its timeout."""


class GeminiAuthenticationError(FileTaggerError):
    """Raised when Gemini authentication fails."""


class OpenRouterUnavailableError(FileTaggerError):
    """Raised when OpenRouter provider operations are unavailable."""


class OpenRouterAuthenticationError(FileTaggerError):
    """Raised when OpenRouter rejects the API key (HTTP 401)."""


class OpenRouterInsufficientCreditsError(FileTaggerError):
    """Raised when OpenRouter reports insufficient credits (HTTP 402)."""


class OpenRouterAccessDeniedError(FileTaggerError):
    """Raised when OpenRouter blocks access, e.g. spend limit or disabled key (HTTP 403)."""


class OpenRouterModelNotFoundError(FileTaggerError):
    """Raised when OpenRouter reports an unknown model or no provider (HTTP 404)."""


class OpenRouterBadRequestError(FileTaggerError):
    """Raised when OpenRouter rejects a malformed request (HTTP 400)."""


class OpenRouterRateLimitError(OpenRouterUnavailableError):
    """Raised when OpenRouter keeps rate limiting after retries (HTTP 429)."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class OpenRouterProviderUnavailableError(OpenRouterUnavailableError):
    """Raised when OpenRouter stays unavailable after retries (HTTP 502)."""


class CloudCostConfirmationRequiredError(FileTaggerError):
    """Raised when a Gemini operation needs explicit local preflight approval."""

    def __init__(self, estimate: Any) -> None:
        super().__init__(
            "Gemini cloud processing requires cost preflight confirmation."
        )
        self.estimate = estimate


class DirectoryScanSourceChangedError(FileTaggerError):
    """Raised when a directory-scan source changed after local preflight."""

    def __init__(self, file_path: str) -> None:
        super().__init__(
            f"Directory-scan source changed after preflight: {file_path}"
        )
        self.file_path = file_path


class DirectoryScanCancelledError(FileTaggerError):
    """Raised when directory preflight or analysis is cancelled."""


class DirectoryScanProviderChangedError(FileTaggerError):
    """Raised when the active provider changes after directory preflight."""

    def __init__(
        self,
        preflight_provider: str,
        active_provider: str,
    ) -> None:
        super().__init__(
            "The active AI provider changed after directory preflight "
            f"({preflight_provider} -> {active_provider})."
        )
        self.preflight_provider = preflight_provider
        self.active_provider = active_provider


class UnsupportedDocumentFileError(FileTaggerError):
    """Raised when a file format cannot be extracted by the current parser."""

    def __init__(self, file_path: str, file_type: str, reason: str) -> None:
        super().__init__(reason)
        self.file_path = file_path
        self.file_type = file_type
        self.reason = reason


class ModelMissingError(FileTaggerError):
    """Raised when a required Ollama model is not installed."""


class ModelIncompatibleError(FileTaggerError):
    """Raised when an installed model lacks a required capability."""


class GenerationContextRejectedError(ModelIncompatibleError):
    """Raised when generation input cannot fit the model context."""


class StructuredOutputError(ModelIncompatibleError, ValueError):
    """Raised when a model cannot produce the requested structured output."""


class GeminiStructuredOutputError(StructuredOutputError):
    """Raised when Gemini cannot produce the requested structured output."""


class OpenRouterDecisionError(StructuredOutputError):
    """Raised when OpenRouter returns a malformed, missing, or refused decision answer."""


class UncitedAnswerError(StructuredOutputError):
    """Raised when an answer cannot be tied to retrieved indexed evidence."""


class ModelRecommendationError(FileTaggerError):
    """Raised when local hardware cannot support a required model role."""


class EmbeddingContextRejectedError(FileTaggerError):
    """Raised when content cannot fit the embedding model without truncation."""


class OcrError(FileTaggerError):
    """Raised when a required OCR stage cannot extract usable content."""


class PasswordEncryptionError(FileTaggerError):
    """Raised when configuration encryption or password handling fails."""


class CredentialFormatError(PasswordEncryptionError):
    """Raised when credential metadata is incomplete or unsupported."""


class CredentialRecoveryError(PasswordEncryptionError):
    """Raised when recovery or reset cannot be completed safely."""


class IndexTransactionError(FileTaggerError):
    """Raised when a file revision cannot be indexed transactionally."""


class DatabaseExtensionError(FileTaggerError):
    """Raised when required SQLite search extensions cannot be loaded."""
