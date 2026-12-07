"""Embedding models. The embedding model is fixed (independent of the chat LLM), so the
vector index never has to be rebuilt when you switch between Ollama and Gemini."""
from __future__ import annotations

import hashlib
import re

import numpy as np
from langchain_core.embeddings import Embeddings

from parkwise.config import Settings, get_settings

_STOP = set("""a an the and or of to in on at for from by with is are was were be been do does did can could
i me my we you your it its this that these those there here what which who how when where why will would
should shall may might must have has had not no yes if then than so as about into up down out over please""".split())


def _stem(tok: str) -> str:
    for suf in ("ing", "ies", "ed", "es", "s"):
        if len(tok) > len(suf) + 2 and tok.endswith(suf):
            return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


class HashingEmbeddings(Embeddings):
    """Offline lexical embeddings (hashed word stems + character trigrams).

    No model download, fully deterministic: used for CI, unit tests and as a baseline in the
    evaluation. Production uses nomic-embed-text through Ollama."""

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.md5(feature.encode()).digest()[:8], "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = re.findall(r"[a-zçğıöşü0-9]+", text.lower())
        tokens = [_stem(t) for t in words if t not in _STOP] or words or ["<empty>"]  # never a zero vector
        for tok in tokens:
            i, sign = self._bucket("w:" + tok)
            vec[i] += sign * 1.0
            padded = f"#{tok}#"
            for j in range(len(padded) - 2):
                i, sign = self._bucket("c:" + padded[j:j + 3])
                vec[i] += sign * 0.3
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class PrefixedEmbeddings(Embeddings):
    """nomic-embed-text expects task prefixes; they noticeably improve retrieval quality."""

    def __init__(self, inner: Embeddings, query_prefix: str = "search_query: ", doc_prefix: str = "search_document: "):
        self.inner, self.query_prefix, self.doc_prefix = inner, query_prefix, doc_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self.query_prefix + text)


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    s = settings or get_settings()
    if s.embeddings_provider == "hashing":
        return HashingEmbeddings()
    from langchain_ollama import OllamaEmbeddings

    emb = OllamaEmbeddings(model=s.ollama_embed_model, base_url=s.ollama_base_url)
    return PrefixedEmbeddings(emb) if "nomic" in s.ollama_embed_model else emb
