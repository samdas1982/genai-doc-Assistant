import hashlib
from typing import Any, Dict, List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.core.logging import get_logger
from app.services.document_loader import DocumentChunk

logger = get_logger(__name__)


class VectorStore:
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    COLLECTION_NAME = "documents"

    def __init__(self):
        logger.info("Initialising vector store at '%s'", settings.CHROMA_PERSIST_DIR)
        self._embedder = SentenceTransformer(self.EMBEDDING_MODEL)
        self._client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self._col = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        embeddings = self._embedder.encode(texts, show_progress_bar=False).tolist()
        ids = [self._chunk_id(c) for c in chunks]
        self._col.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=[c.metadata for c in chunks],
        )
        logger.info("Upserted %d chunks into vector store", len(chunks))
        return len(chunks)

    def search(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        top_k = top_k or settings.TOP_K_RESULTS
        n = min(top_k, self._col.count())
        if n == 0:
            return []

        q_emb = self._embedder.encode([query], show_progress_bar=False).tolist()
        results = self._col.query(
            query_embeddings=q_emb,
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            hits.append({"text": doc, "metadata": meta, "score": round(1 - dist, 4)})
        return hits

    def delete_source(self, source_name: str) -> int:
        res = self._col.get(where={"source": source_name})
        if res["ids"]:
            self._col.delete(ids=res["ids"])
            logger.info("Deleted %d chunks for source '%s'", len(res["ids"]), source_name)
            return len(res["ids"])
        return 0

    def list_sources(self) -> List[str]:
        meta = self._col.get(include=["metadatas"])["metadatas"]
        return sorted({m["source"] for m in meta})

    def count(self) -> int:
        return self._col.count()

    def _chunk_id(self, chunk: DocumentChunk) -> str:
        key = f"{chunk.metadata['source']}::{chunk.metadata['chunk_index']}"
        return hashlib.md5(key.encode()).hexdigest()
