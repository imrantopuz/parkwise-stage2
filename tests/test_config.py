from datetime import datetime

from parkwise.config import Settings


def test_defaults_use_local_cpu_model_and_weaviate():
    s = Settings(_env_file=None)
    assert s.llm_provider == "ollama"
    assert s.ollama_cpu_only is True
    assert s.vector_backend == "weaviate"
    assert s.embeddings_provider == "ollama"


def test_environment_overrides_and_gemini_key_alias(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    monkeypatch.setenv("CLOCK_OVERRIDE", "2026-11-16T12:00")
    s = Settings(_env_file=None)
    assert s.llm_provider == "gemini"
    assert s.google_api_key.get_secret_value() == "secret-key", "GEMINI_API_KEY alias not used"
    assert "secret-key" not in repr(s)  # secrets are not printed
    assert s.clock_override == datetime(2026, 11, 16, 12, 0)


def test_openai_settings_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    s = Settings(_env_file=None)
    assert s.llm_provider == "openai" and s.openai_model == "gpt-4.1-mini"
    assert s.openai_api_key.get_secret_value() == "sk-secret" and "sk-secret" not in repr(s)
