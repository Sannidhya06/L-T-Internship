"""Dense vector retrieval reusing Day 8's embedded Qdrant infrastructure.

Supports both:
- Day 8 baseline English model: ``sentence-transformers/all-MiniLM-L6-v2``
- Day 9 multilingual retrieval model: ``intfloat/multilingual-e5-small``
  (100+ languages including Tamil ``ta`` and English ``en``, 384 dimensions)

Automatically applies E5's documented ``"query: "`` / ``"passage: "`` prefixes
when using an E5 model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from qdrant_client import QdrantClient

from Day8.ingest.embedder import DEFAULT_MODEL_NAME as DAY8_MODEL_NAME, embed_texts, load_embedding_model
from Day8.ingest.vector_store import (
    DEFAULT_STORAGE_PATH as DAY8_STORAGE_PATH,
    open_qdrant_client,
    store_chunks,
)
from Day9.retrieval.chunk_loader import DEFAULT_DAY8_COLLECTION, MetadataFilter

DEFAULT_MULTILINGUAL_MODEL_NAME = "intfloat/multilingual-e5-small"
DEFAULT_DAY9_STORAGE_PATH = Path(__file__).resolve().parent.parent / "qdrant_storage"
DEFAULT_DAY9_COLLECTION = "day9_chunks_heading_me5"


def _is_e5_model(model_name: str) -> bool:
    return "e5" in model_name.lower()


def format_query_for_model(query: str, model_name: str) -> str:
    """Apply required retrieval prefix for E5 models."""
    cleaned = query.strip()
    if _is_e5_model(model_name) and not cleaned.lower().startswith("query:"):
        return f"query: {cleaned}"
    return cleaned


def format_passage_for_model(text: str, model_name: str) -> str:
    """Apply required passage prefix for E5 models."""
    cleaned = text.strip()
    if _is_e5_model(model_name) and not cleaned.lower().startswith("passage:"):
        return f"passage: {cleaned}"
    return cleaned


def build_multilingual_index(
    chunks: Sequence[dict[str, Any]],
    *,
    model_name: str = DEFAULT_MULTILINGUAL_MODEL_NAME,
    storage_path: Path = DEFAULT_DAY9_STORAGE_PATH,
    collection_name: str = DEFAULT_DAY9_COLLECTION,
    model: Any | None = None,
    client: QdrantClient | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Embed existing Day 8 chunks with a configurable model into a separate Day 9 collection."""
    if not chunks:
        raise ValueError("Cannot build dense index from an empty chunk list.")

    passages = [format_passage_for_model(str(c.get("text", "")), model_name) for c in chunks]
    embeddings = embed_texts(
        passages,
        model=model,
        model_name=model_name,
        batch_size=batch_size,
    )
    return store_chunks(
        chunks,
        embeddings,
        collection_name=collection_name,
        model_name=model_name,
        storage_path=storage_path,
        client=client,
        recreate=True,
    )


class DenseRetriever:
    """Configurable Qdrant cosine-similarity retriever with metadata filtering."""

    def __init__(
        self,
        *,
        storage_path: Path = DAY8_STORAGE_PATH,
        collection_name: str = DEFAULT_DAY8_COLLECTION,
        model_name: str = DAY8_MODEL_NAME,
        model: Any | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.storage_path = Path(storage_path)
        self.collection_name = collection_name
        self.model_name = model_name
        self._model = model
        self._client = client
        self._owns_client = client is None

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = load_embedding_model(self.model_name)
        return self._model

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            self._client = open_qdrant_client(self.storage_path)
        return self._client

    def close(self) -> None:
        """Close the underlying Qdrant client if owned by this instance."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the top-``top_k`` chunks by cosine similarity."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        db_client = self._get_client()
        if not db_client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Collection {self.collection_name!r} not found at {self.storage_path}."
            )

        encoded_query = format_query_for_model(cleaned, self.model_name)
        query_vec = embed_texts(
            [encoded_query],
            model=self._get_model(),
            model_name=self.model_name,
        )[0]

        qdrant_filter = metadata_filter.to_qdrant_filter() if metadata_filter else None
        # Fetch extra candidates when section substring post-filtering is active.
        fetch_limit = max(top_k * 5, 100) if (metadata_filter and metadata_filter.section) else top_k

        response = db_client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=qdrant_filter,
            limit=fetch_limit,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            item = {
                "chunk_id": str(payload.get("chunk_id", "")),
                "chunk_index": int(payload.get("chunk_index", 0)),
                "strategy": str(payload.get("strategy", "")),
                "source": str(payload.get("source", "")),
                "source_url": str(payload.get("source_url", "")),
                "page_number": int(payload.get("page_number", 0)),
                "page_numbers": [int(p) for p in payload.get("page_numbers", [])],
                "section_heading": str(payload.get("section_heading", "")),
                "content_type": str(payload.get("content_type", "text")),
                "token_count": int(payload.get("token_count", 0)),
                "text": str(payload.get("text", "")),
                "dense_score": float(point.score),
                "score": float(point.score),
            }
            if metadata_filter is not None and not metadata_filter.matches(item):
                continue
            item["dense_rank"] = len(results) + 1
            results.append(item)
            if len(results) >= top_k:
                break

        return results
