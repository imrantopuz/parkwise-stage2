"""One switch for the LLM options: a local CPU model through Ollama, Gemini, or OpenAI."""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from parkwise.config import Provider, Settings, get_settings


class LLMConfigError(RuntimeError):
    pass


def get_chat_model(provider: Provider | None = None, settings: Settings | None = None) -> BaseChatModel:
    s = settings or get_settings()
    provider = provider or s.llm_provider

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=s.ollama_model,
            base_url=s.ollama_base_url,
            temperature=s.llm_temperature,
            num_ctx=4096,
            num_predict=s.llm_max_tokens,
            num_gpu=0 if s.ollama_cpu_only else None,  # 0 = keep every layer on the CPU
            keep_alive="30m",
            client_kwargs={"timeout": s.llm_timeout_s},
        )

    if provider == "gemini":
        if not s.google_api_key or not s.google_api_key.get_secret_value():
            raise LLMConfigError("GOOGLE_API_KEY (or GEMINI_API_KEY) is not set; cannot use the Gemini provider.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=s.gemini_model,
            google_api_key=s.google_api_key.get_secret_value(),
            temperature=s.llm_temperature,
            max_output_tokens=s.llm_max_tokens,
            max_retries=2,
            timeout=s.llm_timeout_s,
        )

    if provider == "openai":
        if not s.openai_api_key or not s.openai_api_key.get_secret_value():
            raise LLMConfigError("OPENAI_API_KEY is not set; cannot use the OpenAI provider.")
        from langchain_openai import ChatOpenAI

        kwargs: dict = {
            "model": s.openai_model,
            "api_key": s.openai_api_key.get_secret_value(),
            "max_tokens": s.llm_max_tokens,
            "max_retries": 2,
            "timeout": s.llm_timeout_s,
        }
        if s.openai_base_url:
            kwargs["base_url"] = s.openai_base_url
        if _supports_temperature(s.openai_model):
            kwargs["temperature"] = s.llm_temperature
        return ChatOpenAI(**kwargs)

    raise LLMConfigError(f"Unknown LLM provider: {provider!r}")


def _supports_temperature(model: str) -> bool:
    """OpenAI reasoning models (o-series, gpt-5 family) reject a custom temperature."""
    return not model.lower().startswith(("o1", "o3", "o4", "gpt-5"))


def model_name(provider: Provider, settings: Settings | None = None) -> str:
    s = settings or get_settings()
    return {"ollama": s.ollama_model, "gemini": s.gemini_model, "openai": s.openai_model}[provider]
