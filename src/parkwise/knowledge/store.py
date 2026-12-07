"""Vector store for static knowledge: Weaviate (hybrid vector + BM25 search) or in-memory."""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from parkwise.config import Settings
from parkwise.guardrails.pii import PIIDetector
from parkwise.knowledge.chunking import load_documents

log = logging.getLogger(__name__)
ATTRIBUTES = ["chunk_id", "doc_id", "section_id", "title", "heading", "source"]


@dataclass
class IngestStats:
    chunks: int
    masked_entities: dict[str, int]
    backend: str
    collection: str


class KnowledgeBase:
    def __init__(self, settings: Settings, embeddings: Embeddings, pii: PIIDetector | None = None):
        self.settings = settings
        self.embeddings = embeddings
        self.pii = pii
        self.backend = settings.vector_backend
        self.collection = settings.weaviate_collection
        self._client = None
        self._memory: InMemoryVectorStore | None = None

    # ----------------------------------------------------------- connection
    def _weaviate(self):
        if self._client is None:
            import weaviate

            s = self.settings
            last_exc = None
            for attempt in range(10):
                try:
                    if s.weaviate_embedded:
                        self._client = weaviate.connect_to_embedded(
                            version="1.32.0",
                            persistence_data_path=str(Path(s.weaviate_embedded_dir) / "data"),
                            binary_path=str(Path(s.weaviate_embedded_dir) / "bin"),
                            port=s.weaviate_http_port, grpc_port=s.weaviate_grpc_port,
                            environment_variables={"CLUSTER_ADVERTISE_ADDR": "127.0.0.1", "LOG_LEVEL": "warning"},
                        )
                    else:
                        self._client = weaviate.connect_to_local(
                            host=s.weaviate_host, port=s.weaviate_http_port, grpc_port=s.weaviate_grpc_port)
                    break
                except Exception as exc:  # Weaviate container may still be starting
                    last_exc = exc
                    log.info("Waiting for Weaviate (attempt %s): %s", attempt + 1, exc)
                    time.sleep(3)
            if self._client is None:
                raise RuntimeError(f"Cannot connect to Weaviate: {last_exc}")
        return self._client

    def _store(self):
        if self.backend == "memory":
            if self._memory is None:
                self._memory = InMemoryVectorStore(self.embeddings)
            return self._memory
        from langchain_weaviate import WeaviateVectorStore

        return WeaviateVectorStore(client=self._weaviate(), index_name=self.collection, text_key="text",
                                   embedding=self.embeddings, attributes=ATTRIBUTES)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # --------------------------------------------------------------- ingest
    def ingest(self, docs_dir: Path | str | None = None) -> IngestStats:
        """(Re)build the index. PII in source documents is masked BEFORE embedding."""
        docs = load_documents(docs_dir or self.settings.docs_dir)
        masked: dict[str, int] = {}
        if self.pii:
            for d in docs:
                d.page_content, findings = self.pii.mask(d.page_content)
                for f in findings:
                    masked[f.entity] = masked.get(f.entity, 0) + 1
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, "parkwise:" + d.metadata["chunk_id"])) for d in docs]

        if self.backend == "memory":
            self._memory = InMemoryVectorStore(self.embeddings)
            self._memory.add_documents(docs, ids=ids)
        else:
            client = self._weaviate()
            if client.collections.exists(self.collection):
                client.collections.delete(self.collection)
            self._store().add_documents(docs, uuids=ids)
        log.info("Ingested %s chunks into %s (%s); masked PII: %s", len(docs), self.collection, self.backend, masked)
        return IngestStats(len(docs), masked, self.backend, self.collection)

    def count(self) -> int:
        if self.backend == "memory":
            return len(self._memory.store) if self._memory else 0
        client = self._weaviate()
        if not client.collections.exists(self.collection):
            return 0
        return client.collections.get(self.collection).aggregate.over_all(total_count=True).total_count

    # --------------------------------------------------------------- search
    def search(self, query: str, k: int | None = None) -> list[Document]:
        k = k or self.settings.retrieval_k
        store = self._store()
        if self.backend == "weaviate":
            pairs = store.similarity_search_with_score(query, k=k, alpha=self.settings.hybrid_alpha)
        else:
            pairs = store.similarity_search_with_score(query, k=k)
        out = []
        for doc, score in pairs:
            doc.metadata["score"] = round(float(score), 4)
            out.append(doc)
        return out
