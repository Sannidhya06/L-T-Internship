"""Evaluate semantic FAQ search using hit-rate@3 against Qdrant."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from embed import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_FAQS_PATH,
    DEFAULT_MODEL_NAME,
    DEFAULT_STORAGE_PATH,
    load_embedding_model,
    load_faqs,
    open_qdrant_client,
)
from search import search_faqs

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TEST_QUERIES_PATH = BASE_DIR / "data" / "test_queries.json"
DEFAULT_RESULTS_PATH = BASE_DIR / "results" / "evaluation_results.csv"

RESULT_COLUMNS = [
    "query_id",
    "query",
    "expected_faq_id",
    "retrieved_top3_ids",
    "top3_scores",
    "hit_at_3",
]


def load_test_queries(
    queries_path: Path = DEFAULT_TEST_QUERIES_PATH,
    faqs_path: Path = DEFAULT_FAQS_PATH,
) -> list[dict[str, str]]:
    """Load predefined test queries and validate that every expected_faq_id exists."""
    valid_ids = {faq["faq_id"] for faq in load_faqs(faqs_path)}
    with queries_path.open("r", encoding="utf-8") as fh:
        queries = json.load(fh)

    if not isinstance(queries, list) or not queries:
        raise ValueError("Test queries file must contain a non-empty JSON list.")

    seen_qids: set[str] = set()
    for item in queries:
        qid = str(item["query_id"]).strip()
        expected = str(item["expected_faq_id"]).strip()
        if not qid or qid in seen_qids:
            raise ValueError(f"Duplicate or empty query_id: {qid!r}")
        if expected not in valid_ids:
            raise ValueError(f"Query {qid} references unknown expected_faq_id: {expected!r}")
        seen_qids.add(qid)
    return queries


def run_evaluation(
    *,
    queries_path: Path = DEFAULT_TEST_QUERIES_PATH,
    faqs_path: Path = DEFAULT_FAQS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    storage_path: Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    top_k: int = 3,
    model: Any | None = None,
    client: QdrantClient | None = None,
) -> dict[str, Any]:
    """Run all test queries against Qdrant, compute hit-rate@3, and write CSV."""
    queries = load_test_queries(queries_path, faqs_path)
    owns_client = client is None
    db_client = client if client is not None else open_qdrant_client(storage_path)
    encoder = model if model is not None else load_embedding_model(model_name)

    rows: list[dict[str, Any]] = []
    hits = 0

    try:
        for item in queries:
            qid = item["query_id"]
            query_text = item["query"]
            expected_id = item["expected_faq_id"]

            matches = search_faqs(
                query_text,
                top_k=top_k,
                storage_path=storage_path,
                collection_name=collection_name,
                model_name=model_name,
                model=encoder,
                client=db_client,
            )
            retrieved_ids = [m["faq_id"] for m in matches]
            retrieved_scores = [f"{m['score']:.4f}" for m in matches]
            is_hit = expected_id in retrieved_ids
            hits += int(is_hit)

            rows.append(
                {
                    "query_id": qid,
                    "query": query_text,
                    "expected_faq_id": expected_id,
                    "retrieved_top3_ids": "|".join(retrieved_ids),
                    "top3_scores": "|".join(retrieved_scores),
                    "hit_at_3": "HIT" if is_hit else "MISS",
                }
            )
    finally:
        if owns_client:
            db_client.close()

    total = len(queries)
    hit_rate_pct = (hits / total) * 100.0

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "total_queries": total,
        "hits": hits,
        "hit_rate_at_3_pct": hit_rate_pct,
        "results": rows,
        "results_path": str(results_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate semantic FAQ retrieval using hit-rate@3.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    args = parser.parse_args(argv)

    summary = run_evaluation(collection_name=args.collection, model_name=args.model)

    print("=" * 80)
    print("SEMANTIC FAQ SEARCH EVALUATION (Hit-rate@3)")
    print("=" * 80)
    for row in summary["results"]:
        print(f"{row['query_id']} | {row['hit_at_3']:4s} | Expected: {row['expected_faq_id']} | Top-3: [{row['retrieved_top3_ids']}]")
        print(f"    Query: {row['query']}")
    print("-" * 80)
    print(
        f"Hits: {summary['hits']} / {summary['total_queries']} | "
        f"Hit-rate@3 = {summary['hit_rate_at_3_pct']:.1f}%"
    )
    print(f"Saved detailed results to: {summary['results_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
