"""Generate local Sentence Transformer embeddings for 50 FAQs and store them in Qdrant.

Uses:
- Embedding model: sentence-transformers/all-MiniLM-L6-v2 (local, no LLM API calls)
- Vector database: Qdrant (persistent local embedded storage via QdrantClient(path=...))
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FAQS_PATH = BASE_DIR / "data" / "faqs.json"
DEFAULT_STORAGE_PATH = BASE_DIR / "qdrant_storage"
DEFAULT_COLLECTION_NAME = "hospital_equipment_faqs"
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_faqs(faqs_path: Path = DEFAULT_FAQS_PATH) -> list[dict[str, str]]:
    """Load and validate FAQ records from JSON."""
    if not faqs_path.exists():
        raise FileNotFoundError(f"FAQ dataset not found at {faqs_path}")

    with faqs_path.open("r", encoding="utf-8") as fh:
        faqs = json.load(fh)

    if not isinstance(faqs, list) or not faqs:
        raise ValueError("FAQ dataset must be a non-empty JSON list.")

    seen_ids: set[str] = set()
    required_keys = {"faq_id", "question", "answer", "category"}
    for idx, item in enumerate(faqs, start=1):
        if not isinstance(item, dict) or not required_keys.issubset(item.keys()):
            raise ValueError(f"FAQ entry #{idx} must contain keys: {sorted(required_keys)}")
        faq_id = str(item["faq_id"]).strip()
        if not faq_id or faq_id in seen_ids:
            raise ValueError(f"Duplicate or empty faq_id detected: {faq_id!r}")
        seen_ids.add(faq_id)
    return faqs


def compute_dataset_hash(faqs: list[dict[str, str]], model_name: str) -> str:
    """Compute a deterministic SHA-256 fingerprint of dataset content and model name."""
    canonical = json.dumps({"model": model_name, "faqs": faqs}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def format_faq_document(faq: dict[str, str]) -> str:
    """Combine FAQ question and answer for richer semantic embedding."""
    return f"Question: {faq['question']} Answer: {faq['answer']}"


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME):
    """Load the local SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def open_qdrant_client(storage_path: Path = DEFAULT_STORAGE_PATH) -> QdrantClient:
    """Open a persistent local Qdrant client."""
    storage_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(storage_path))


def _collection_is_up_to_date(
    client: QdrantClient,
    collection_name: str,
    expected_count: int,
    dataset_hash: str,
    model_name: str,
) -> tuple[bool, int]:
    """Check if stored Qdrant collection already matches the dataset and model."""
    if not client.collection_exists(collection_name):
        return False, 0

    info = client.get_collection(collection_name)
    stored_count = int(info.points_count or 0)
    if stored_count != expected_count:
        return False, 0

    vectors_cfg = info.config.params.vectors
    dim = int(vectors_cfg.size) if hasattr(vectors_cfg, "size") else 0

    points, _ = client.scroll(collection_name=collection_name, limit=1, with_payload=True, with_vectors=False)
    if not points:
        return False, dim
    payload = points[0].payload or {}
    matches = payload.get("dataset_hash") == dataset_hash and payload.get("model_name") == model_name
    return matches, dim


def embed_and_store(
    *,
    faqs_path: Path = DEFAULT_FAQS_PATH,
    storage_path: Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    force: bool = False,
    model: Any | None = None,
    client: QdrantClient | None = None,
) -> dict[str, Any]:
    """Embed FAQs locally and upsert vectors into Qdrant."""
    faqs = load_faqs(faqs_path)
    dataset_hash = compute_dataset_hash(faqs, model_name)

    owns_client = client is None
    db_client = client if client is not None else open_qdrant_client(storage_path)

    try:
        if not force:
            up_to_date, existing_dim = _collection_is_up_to_date(
                db_client, collection_name, len(faqs), dataset_hash, model_name
            )
            if up_to_date:
                return {
                    "faqs_processed": len(faqs),
                    "embedding_dim": existing_dim,
                    "vectors_stored": len(faqs),
                    "collection_name": collection_name,
                    "model_name": model_name,
                    "skipped_recompute": True,
                }

        encoder = model if model is not None else load_embedding_model(model_name)
        documents = [format_faq_document(faq) for faq in faqs]
        embeddings = encoder.encode(documents, normalize_embeddings=True)

        # Validate consistent dimensions across all generated vectors.
        vectors_list = [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in embeddings]
        if len(vectors_list) != len(faqs):
            raise ValueError(f"Expected {len(faqs)} embeddings, got {len(vectors_list)}.")
        embedding_dim = len(vectors_list[0])
        if embedding_dim <= 0 or any(len(v) != embedding_dim for v in vectors_list):
            raise ValueError("Inconsistent or empty embedding vector dimensions detected.")

        if db_client.collection_exists(collection_name):
            db_client.delete_collection(collection_name)

        db_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=idx,
                vector=vectors_list[idx - 1],
                payload={
                    "faq_id": faq["faq_id"],
                    "category": faq["category"],
                    "question": faq["question"],
                    "answer": faq["answer"],
                    "model_name": model_name,
                    "dataset_hash": dataset_hash,
                },
            )
            for idx, faq in enumerate(faqs, start=1)
        ]
        db_client.upsert(collection_name=collection_name, points=points, wait=True)

        stored_count = int(db_client.count(collection_name=collection_name, exact=True).count)
        if stored_count != len(faqs):
            raise RuntimeError(f"Verification failed: expected {len(faqs)} stored vectors, found {stored_count}.")

        return {
            "faqs_processed": len(faqs),
            "embedding_dim": embedding_dim,
            "vectors_stored": stored_count,
            "collection_name": collection_name,
            "model_name": model_name,
            "skipped_recompute": False,
        }
    finally:
        if owns_client:
            db_client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embed FAQs and store vectors in Qdrant.")
    parser.add_argument("--force", action="store_true", help="Force regeneration even if dataset/model unchanged.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    args = parser.parse_args(argv)

    summary = embed_and_store(
        collection_name=args.collection,
        model_name=args.model,
        force=args.force,
    )
    status = "Reused existing vectors (unchanged dataset/model)" if summary["skipped_recompute"] else "Generated & stored vectors"
    print(f"Status: {status}")
    print(f"Model: {summary['model_name']}")
    print(f"Collection: {summary['collection_name']}")
    print(f"FAQs processed: {summary['faqs_processed']}")
    print(f"Embedding dimensions: {summary['embedding_dim']}")
    print(f"Vectors stored: {summary['vectors_stored']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
