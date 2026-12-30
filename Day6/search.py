"""Semantic FAQ search CLI backed by Sentence Transformers and Qdrant.

Retrieves the top-k (default: 3) most semantically similar FAQ entries using
cosine similarity. Does not call any generative LLM API.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from embed import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_STORAGE_PATH,
    load_embedding_model,
    open_qdrant_client,
)


def search_faqs(
    query: str,
    *,
    top_k: int = 3,
    storage_path: Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    model: Any | None = None,
    client: QdrantClient | None = None,
) -> list[dict[str, Any]]:
    """Return top_k FAQ matches sorted by descending cosine similarity."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    owns_client = client is None
    db_client = client if client is not None else open_qdrant_client(storage_path)

    try:
        if not db_client.collection_exists(collection_name):
            raise RuntimeError(
                f"Vector collection {collection_name!r} does not exist. "
                "Run `python Day6/embed.py` first to generate and store FAQ embeddings."
            )

        encoder = model if model is not None else load_embedding_model(model_name)
        encoded = encoder.encode([cleaned_query], normalize_embeddings=True)
        first_vec = encoded[0]
        query_vector = first_vec.tolist() if hasattr(first_vec, "tolist") else list(first_vec)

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
                    "faq_id": str(payload.get("faq_id", "")),
                    "category": str(payload.get("category", "")),
                    "question": str(payload.get("question", "")),
                    "answer": str(payload.get("answer", "")),
                    "score": float(point.score),
                }
            )
        results.sort(key=lambda item: item["score"], reverse=True)
        return results
    finally:
        if owns_client:
            db_client.close()


def format_results(query: str, results: list[dict[str, Any]]) -> str:
    """Format ranked FAQ search results for readable terminal output."""
    lines = [f"\nQuery: {query}", f"Top {len(results)} Semantic Matches:", "-" * 72]
    for rank, item in enumerate(results, start=1):
        lines.append(
            f"[{rank}] {item['faq_id']} | Category: {item['category']} | "
            f"Cosine Similarity: {item['score']:.4f}"
        )
        lines.append(f"    Q: {item['question']}")
        lines.append(f"    A: {item['answer']}")
        lines.append("-" * 72)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Semantic FAQ Search using Qdrant + Sentence Transformers.")
    parser.add_argument("--query", type=str, default=None, help="Single natural-language question to search.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results to return (default: 3).")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    args = parser.parse_args(argv)

    if args.query is not None and not args.query.strip():
        print("Error: Search query cannot be empty.", file=sys.stderr)
        return 1

    try:
        client = open_qdrant_client(DEFAULT_STORAGE_PATH)
    except Exception as exc:
        print(f"Database error: unable to open Qdrant storage: {exc}", file=sys.stderr)
        return 1

    try:
        if not client.collection_exists(args.collection):
            print(
                f"Database error: collection {args.collection!r} not found. Run `python Day6/embed.py` first.",
                file=sys.stderr,
            )
            return 1

        model = load_embedding_model(args.model)

        if args.query is not None:
            results = search_faqs(
                args.query,
                top_k=args.top_k,
                collection_name=args.collection,
                model_name=args.model,
                model=model,
                client=client,
            )
            print(format_results(args.query, results))
            return 0

        print(f"Hospital Equipment Semantic FAQ Search (collection: {args.collection})")
        print("Ask a question, or type 'exit' / 'quit' to finish.\n")
        while True:
            try:
                user_query = input("Search> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting search.")
                break

            if not user_query:
                print("Please enter a non-empty question (or type 'exit' to quit).")
                continue
            if user_query.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            results = search_faqs(
                user_query,
                top_k=args.top_k,
                collection_name=args.collection,
                model_name=args.model,
                model=model,
                client=client,
            )
            print(format_results(user_query, results))
            print()
        return 0
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected search/database error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
