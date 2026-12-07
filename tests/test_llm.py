import numpy as np
import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from parkwise.config import Settings
from parkwise.llm.embeddings import HashingEmbeddings, PrefixedEmbeddings, get_embeddings
from parkwise.llm.factory import LLMConfigError, get_chat_model, model_name


def test_ollama_provider_runs_on_cpu():
    s = Settings(_env_file=None, ollama_model="qwen2.5:3b")
    llm = get_chat_model("ollama", s)
    assert isinstance(llm, ChatOllama)
    assert llm.model == "qwen2.5:3b" and llm.num_gpu == 0 and llm.temperature == 0


def test_gemini_provider_requires_key():
    with pytest.raises(LLMConfigError):
        get_chat_model("gemini", Settings(_env_file=None, google_api_key=None))
    llm = get_chat_model("gemini", Settings(_env_file=None, GOOGLE_API_KEY="test-key", gemini_model="gemini-3.8-flash"))
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert model_name("gemini", Settings(_env_file=None, gemini_model="gemini-3.8-flash")) == "gemini-3.8-flash"


def test_openai_provider_requires_key_and_uses_settings():
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        get_chat_model("openai", Settings(_env_file=None, openai_api_key=None))
    s = Settings(_env_file=None, OPENAI_API_KEY="sk-test", openai_model="gpt-4.1-mini", llm_max_tokens=300)
    llm = get_chat_model("openai", s)
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "gpt-4.1-mini" and llm.temperature == 0 and llm.max_tokens == 300
    assert model_name("openai", s) == "gpt-4.1-mini"


def test_openai_reasoning_models_get_no_custom_temperature():
    s = Settings(_env_file=None, OPENAI_API_KEY="sk-test", openai_model="gpt-5-mini",
                 openai_base_url="http://localhost:9999/v1")
    llm = get_chat_model("openai", s)
    assert llm.temperature is None  # gpt-5 / o-series reject temperature=0
    assert llm.openai_api_base == "http://localhost:9999/v1"


def test_hashing_embeddings_are_deterministic_and_semantic_enough():
    emb = HashingEmbeddings()
    a, b = emb.embed_query("height limit upper floors"), emb.embed_query("height limit upper floors")
    assert a == b and abs(np.linalg.norm(a) - 1) < 1e-5
    doc_close, doc_far = emb.embed_documents(["The upper floors have a height limit of 2.1 m",
                                              "Smoking is not allowed"])
    assert np.dot(a, doc_close) > np.dot(a, doc_far)


def test_embeddings_factory_adds_nomic_prefixes():
    assert isinstance(get_embeddings(Settings(_env_file=None, embeddings_provider="hashing")), HashingEmbeddings)
    emb = get_embeddings(Settings(_env_file=None, embeddings_provider="ollama", ollama_embed_model="nomic-embed-text"))
    assert isinstance(emb, PrefixedEmbeddings) and emb.query_prefix == "search_query: "
