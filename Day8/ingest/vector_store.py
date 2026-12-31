"""Persistent local Qdrant vector store for Day 8 PDF chunks.

Reuses Day 6's embedded Qdrant approach (``QdrantClient(path=...)`` with
``Distance.COSINE``) while keeping Day 8 storage and collections completely
isolated from Day 6's ``hospital_equipment_faqs`` collection.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from Day8.ingest.embedder import DEFAULT_MODEL_NAME, embed_query

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_STORAGE_PATH = BASE_DIR / "qdrant_storage"

COLLECTION_BY_STRATEGY = {
    "fixed": "day8_chunks_fixed",
    "heading": "day8_chunks_heading",
}


def collection_name_for_strategy(strategy: str) -> str:
    """Return the isolated Qdrant collection name for a chunking strategy."""
    key = strategy.strip().lower()
    if key not in COLLECTION_BY_STRATEGY:
        raise ValueError(
            f"Unsupported strategy {strategy!r}. Expected one of: {sorted(COLLECTION_BY_STRATEGY)}"
        )
    return COLLECTION_BY_STRATEGY[key]


def open_qdrant_client(storage_path: Path = DEFAULT_STORAGE_PATH) -> QdrantClient:
    """Open a persistent local Qdrant client under Day8 storage."""
    storage_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(storage_path))


def _chunk_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUID-formatted hex string for Qdrant point IDs."""
    digest = hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()
    return f"{digest[0:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"


def store_chunks(
    chunks: Sequence[dict[str, Any]],
    embeddings: Sequence[Sequence[float]],
    *,
    collection_name: str,
    model_name: str = DEFAULT_MODEL_NAME,
    storage_path: Path = DEFAULT_STORAGE_PATH,
    client: QdrantClient | None = None,
    batch_size: int = 64,
    recreate: bool = True,
) -> dict[str, Any]:
    """Store chunk embeddings and metadata in a dedicated Qdrant collection."""
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
        )
    if not chunks:
        raise ValueError("Cannot store an empty list of chunks.")

    vector_dim = len(embeddings[0])
    if vector_dim == 0:
        raise ValueError("Embedding vectors must have non-zero dimension.")

    owns_client = client is None
    db_client = client if client is not None else open_qdrant_client(storage_path)

    try:
        if recreate and db_client.collection_exists(collection_name):
            db_client.delete_collection(collection_name)

        if not db_client.collection_exists(collection_name):
            db_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )

        points: list[PointStruct] = []
        for idx, (chunk, vector) in enumerate(zip(chunks, embeddings)):
            chunk_id = str(chunk.get("chunk_id") or f"{collection_name}_{idx}")
            payload = {
                "chunk_id": chunk_id,
                "chunk_index": int(chunk.get("chunk_index", idx)),
                "strategy": str(chunk.get("strategy", "")),
                "source": str(chunk.get("source", "")),
                "source_url": str(chunk.get("source_url", "")),
                "page_number": int(chunk.get("page_number", 0)),
                "page_numbers": [int(p) for p in chunk.get("page_numbers", [chunk.get("page_number", 0)])],
                "section_heading": str(chunk.get("section_heading", "")),
                "content_type": str(chunk.get("content_type", "text")),
                "token_count": int(chunk.get("token_count", 0)),
                "text": str(chunk.get("text", "")),
                "model_name": model_name,
            }
            points.append(
                PointStruct(
                    id=_chunk_point_id(chunk_id),
                    vector=list(vector),
                    payload=payload,
                )
            )

        for start in range(0, len(points), batch_size):
            db_client.upsert(
                collection_name=collection_name,
                points=points[start : start + batch_size],
            )

        return {
            "collection_name": collection_name,
            "vectors_stored": len(points),
            "embedding_dim": vector_dim,
            "model_name": model_name,
        }
    finally:
        if owns_client:
            db_client.close()


def search_chunks(
    query: str,
    *,
    collection_name: str,
    top_k: int = 3,
    model_name: str = DEFAULT_MODEL_NAME,
    storage_path: Path = DEFAULT_STORAGE_PATH,
    model: Any | None = None,
    client: QdrantClient | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-k semantically matching chunks from Qdrant."""
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    query_vector = embed_query(query, model=model, model_name=model_name)

    owns_client = client is None
    db_client = client if client is not None else open_qdrant_client(storage_path)

    try:
        if not db_client.collection_exists(collection_name):
            raise RuntimeError(
                f"Collection {collection_name!r} does not exist in {storage_path}. "
                "Run `python -m Day8.ingest.main --strategy <fixed|heading>` first."
            )

        response = db_client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                {
                    "chunk_id": str(payload.get("chunk_id", "")),
                    "source": str(payload.get("source", "")),
                    "source_url": str(payload.get("source_url", "")),
                    "page_number": int(payload.get("page_number", 0)),
                    "page_numbers": [int(p) for p in payload.get("page_numbers", [])],
                    "section_heading": str(payload.get("section_heading", "")),
                    "content_type": str(payload.get("content_type", "text")),
                    "strategy": str(payload.get("strategy", "")),
                    "token_count": int(payload.get("token_count", 0)),
                    "text": str(payload.get("text", "")),
                    "score": float(point.score),
                }
            )
        results.sort(key=lambda item: item["score"], reverse=True)
        return results
    finally:
        if owns_client:
            db_client.close()
