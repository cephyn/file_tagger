import pytest

from file_tagger.config import Config
from file_tagger.adapters.lmstudio.urls import validate_lmstudio_base_url


def test_config_defaults_to_lmstudio_provider(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "default"))

    config = Config("test-password")

    assert config.get_ai_provider() == "lmstudio"
    assert config.get_lmstudio_base_url() == "http://localhost:1235/v1"
    assert config.get_gemini_api_key() is None


def test_config_migrates_legacy_lmstudio_port(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "legacy-lmstudio"))

    config = Config("test-password")
    config.config_data["lmstudio_base_url"] = "http://127.0.0.1:1234"
    config.save()

    reloaded = Config("test-password")

    assert reloaded.get_lmstudio_base_url() == "http://localhost:1235/v1"


def test_config_normalizes_legacy_ollama_provider(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "legacy"))

    config = Config("test-password")
    config.config_data["ai_provider"] = "ollama"
    config.save()

    reloaded = Config("test-password")

    assert reloaded.get_ai_provider() == "lmstudio"


def test_lmstudio_settings_round_trip_only_through_encrypted_config(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "lmstudio"))

    config = Config("test-password")
    config.set_lmstudio_base_url("http://localhost:1235/v1")
    config.set_lmstudio_api_token("lm-studio-test-token")
    config.set_lmstudio_models(
        {
            "generation": "llm-key",
            "decision": "decision-key",
            "embedding": "embedding-key",
        }
    )

    reloaded = Config("test-password")
    encrypted = config.paths.config_file.read_bytes()

    assert reloaded.get_lmstudio_base_url() == "http://localhost:1235/v1"
    assert reloaded.get_lmstudio_api_token() == "lm-studio-test-token"
    assert reloaded.get_lmstudio_models() == {
        "generation": "llm-key",
        "decision": "decision-key",
        "embedding": "embedding-key",
    }
    assert b"lm-studio-test-token" not in encrypted
    assert b"llm-key" not in encrypted
    assert reloaded.config_data["lmstudio_models"]["inference"] == "llm-key"
    assert "generation" not in reloaded.config_data["lmstudio_models"]


def test_lmstudio_model_selections_validate_three_known_roles(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "roles"))
    config = Config("test-password")

    config.set_lmstudio_models(
        {
            "generation": "llm-key",
            "decision": "decision-key",
            "embedding": "embedding-key",
        }
    )

    assert config.get_lmstudio_models()["generation"] == "llm-key"
    with pytest.raises(ValueError, match="Unsupported LM Studio role"):
        config.set_lmstudio_models({"tool": "tool-key"})


@pytest.mark.parametrize(
    "base_url",
    [
        "https://127.0.0.1:1234",
        "http://example.com:1234",
        "http://127.0.0.1:1234?mode=test",
        "http://user:pass@127.0.0.1:1234",
        "http://127.0.0.1",
        "http://127.0.0.1:70000",
    ],
)
def test_invalid_lmstudio_base_url_is_rejected(base_url: str) -> None:
    with pytest.raises(ValueError, match="LM Studio base URL"):
        validate_lmstudio_base_url(base_url)


@pytest.mark.parametrize(
    ("base_url", "normalized"),
    [
        ("http://127.0.0.1:1234", "http://127.0.0.1:1234"),
        ("http://127.0.0.1:1234/", "http://127.0.0.1:1234"),
        ("http://127.0.0.1:1234/v1", "http://127.0.0.1:1234/v1"),
        ("http://localhost:1234/v1/", "http://localhost:1234/v1"),
    ],
)
def test_lmstudio_base_url_accepts_and_normalizes_v1(
    base_url: str,
    normalized: str,
) -> None:
    assert validate_lmstudio_base_url(base_url) == normalized


def test_gemini_key_round_trips_in_encrypted_config(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "round-trip"))

    config = Config("test-password")
    assert config.set_ai_provider("gemini") is True
    config.set_gemini_api_key("test-secret")

    reloaded = Config("test-password")

    assert reloaded.get_ai_provider() == "gemini"
    assert reloaded.get_gemini_api_key() == "test-secret"
    assert "test-secret" not in config.paths.config_file.read_bytes().decode(
        errors="ignore"
    )


def test_gemini_provider_and_api_key_validation(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "validation"))
    config = Config("test-password")

    assert config.set_ai_provider("openai") is False
    assert config.get_ai_provider() == "lmstudio"
    assert config.set_ai_provider("gemini") is True
    assert config.get_ai_provider() == "gemini"

    with pytest.raises(ValueError, match="Gemini API key"):
        config.set_gemini_api_key("   ")


def test_clear_gemini_api_key_round_trips(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "clear"))
    config = Config("test-password")
    config.set_gemini_api_key("stored-secret")

    config.clear_gemini_api_key()

    assert Config("test-password").get_gemini_api_key() is None


def test_openrouter_provider_is_accepted(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "openrouter-provider"))
    config = Config("test-password")

    assert config.set_ai_provider("openrouter") is True
    assert config.get_ai_provider() == "openrouter"
    assert Config("test-password").get_ai_provider() == "openrouter"


def test_openrouter_key_round_trips_in_encrypted_config(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "openrouter-key"))
    config = Config("test-password")

    config.set_openrouter_api_key("sk-or-test-key")

    assert Config("test-password").get_openrouter_api_key() == "sk-or-test-key"
    assert b"sk-or-test-key" not in config.paths.config_file.read_bytes()


def test_clear_openrouter_api_key_round_trips(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "openrouter-clear"))
    config = Config("test-password")
    config.set_openrouter_api_key("sk-or-test-key")

    config.clear_openrouter_api_key()

    assert Config("test-password").get_openrouter_api_key() is None
