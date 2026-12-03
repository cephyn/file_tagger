"""Provider identifiers shared across config, runtime, and UI."""

from __future__ import annotations

LOCAL_PROVIDERS: tuple[str, ...] = ("ollama", "lmstudio")
CLOUD_PROVIDERS: tuple[str, ...] = ("gemini", "openrouter")
AI_PROVIDERS: tuple[str, ...] = ("lmstudio", "gemini", "openrouter")
