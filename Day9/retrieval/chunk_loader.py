"""Load existing Day 8 chunks read-only and apply shared metadata filters.

Reuses Day 8's embedded Qdrant database without mutating or duplicating its
storage files, and provides a single ``MetadataFilter`` abstraction used by
both BM25 keyword retrieval and Qdrant dense retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from Day8.ingest.vector_store import (
    COLLECTION_BY_STRATEGY,
    DEFAULT_STORAGE_PATH as DAY8_STORAGE_PATH,
    open_qdrant_client,
)

DEFAULT_DAY8_COLLECTION = COLLECTION_BY_STRATEGY["heading"]


@dataclass(frozen=True)
class MetadataFilter:
    """Optional metadata constraints shared across BM25 and dense retrieval."""

    source: str | None = None
    page_number: int | None = None
    section: str | None = None
    content_type: str | None = None

    def is_empty(self) -> bool:
        """Return True when no filter criteria are active."""
        return (
            not self.source
            and self.page_number is None
            and not self.section
            and not self.content_type
        )

    def matches(self, chunk: dict[str, Any]) -> bool:
        """Check whether a chunk dictionary satisfies all active filter criteria."""
        if self.source and str(chunk.get("source", "")).strip() != self.source.strip():
            return False

        if self.page_number is not None:
            target_page = int(self.page_number)
            chunk_pages = {int(p) for p in chunk.get("page_numbers", []) if int(p) > 0}
            primary_page = int(chunk.get("page_number", 0))
            if primary_page > 0:
                chunk_pages.add(primary_page)
            if target_page not in chunk_pages:
                return False

        if self.section:
            needle = self.section.strip().lower()
            haystack = str(chunk.get("section_heading", "")).strip().lower()
            if needle not in haystack:
                return False

        if self.content_type:
            if str(chunk.get("content_type", "")).strip().lower() != self.content_type.strip().lower():
                return False

        return True

    def to_qdrant_filter(self) -> Filter | None:
        """Translate exact-match constraints into a native Qdrant ``Filter``.

        Note: ``section`` uses case-insensitive substring matching and is applied
        as a lightweight post-filter after Qdrant returns candidate points.
        """
        must: list[FieldCondition] = []
        if self.source:
            must.append(FieldCondition(key="source", match=MatchValue(value=self.source.strip())))
        if self.page_number is not None:
            must.append(FieldCondition(key="page_numbers", match=MatchValue(value=int(self.page_number))))
        if self.content_type:
            must.append(
                FieldCondition(
                    key="content_type",
                    match=MatchValue(value=self.content_type.strip().lower()),
                )
            )
        return Filter(must=must) if must else None


def load_chunks_from_qdrant(
    *,
    storage_path: Path = DAY8_STORAGE_PATH,
    collection_name: str = DEFAULT_DAY8_COLLECTION,
    client: QdrantClient | None = None,
) -> list[dict[str, Any]]:
    """Read all stored chunk payloads from a Qdrant collection in chunk order."""
    owns_client = client is None
    db_client = client if client is not None else open_qdrant_client(storage_path)
    chunks: list[dict[str, Any]] = []

    try:
        if not db_client.collection_exists(collection_name):
            raise RuntimeError(
                f"Qdrant collection {collection_name!r} not found at {storage_path}. "
                "Run Day 8 ingestion first."
            )

        offset = None
        while True:
            points, offset = db_client.scroll(
                collection_name=collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                chunks.append(
                    {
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
                    }
                )
            if offset is None:
                break
    finally:
        if owns_client:
            db_client.close()

    chunks.sort(key=lambda c: (c["source"], c["chunk_index"], c["chunk_id"]))
    return chunks
