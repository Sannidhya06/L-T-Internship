"""Unit tests for semantic FAQ search, error handling, and hit-rate@3 evaluation."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

DAY6_DIR = Path(__file__).resolve().parent.parent
if str(DAY6_DIR) not in sys.path:
    sys.path.insert(0, str(DAY6_DIR))

import evaluate  # noqa: E402
import search  # noqa: E402


class KeywordAwareFakeEncoder:
    """Simple 4-D encoder mapping topics cleanly for deterministic unit tests."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        vecs = []
        for t in texts:
            low = t.lower()
            if "mri" in low:
                vecs.append([1.0, 0.0, 0.0, 0.0])
            elif "ventilator" in low:
                vecs.append([0.0, 1.0, 0.0, 0.0])
            elif "ultrasound" in low:
                vecs.append([0.0, 0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 0.0, 1.0])
        return vecs


def _seed_small_collection(client: QdrantClient, name: str = "unit_faqs"):
    client.create_collection(name, vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    client.upsert(
        name,
        points=[
            PointStruct(id=1, vector=[1.0, 0.0, 0.0, 0.0], payload={"faq_id": "FAQ001", "category": "MRI", "question": "MRI PM?", "answer": "Every 3-6 months."}),
            PointStruct(id=2, vector=[0.0, 1.0, 0.0, 0.0], payload={"faq_id": "FAQ014", "category": "Ventilator", "question": "Ventilator alarm?", "answer": "Switch to backup."}),
            PointStruct(id=3, vector=[0.0, 0.0, 1.0, 0.0], payload={"faq_id": "FAQ024", "category": "Ultrasound", "question": "Ultrasound bands?", "answer": "Check probe."}),
            PointStruct(id=4, vector=[0.0, 0.0, 0.0, 1.0], payload={"faq_id": "FAQ042", "category": "SLA", "question": "AMC vs CMC?", "answer": "CMC includes parts."}),
        ],
    )


def test_search_returns_top_3_sorted_by_score(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        _seed_small_collection(client)
        results = search.search_faqs(
            "When should I service the MRI?",
            top_k=3,
            collection_name="unit_faqs",
            model=KeywordAwareFakeEncoder(),
            client=client,
        )
        assert len(results) == 3
        assert results[0]["faq_id"] == "FAQ001"
        assert results[0]["score"] >= results[1]["score"] >= results[2]["score"]
        formatted = search.format_results("When should I service the MRI?", results)
        assert "FAQ001" in formatted and "Cosine Similarity" in formatted
    finally:
        client.close()


def test_search_handles_empty_query_and_missing_collection(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant_err"))
    try:
        with pytest.raises(ValueError, match="empty"):
            search.search_faqs("   ", client=client, model=KeywordAwareFakeEncoder())

        with pytest.raises(RuntimeError, match="does not exist"):
            search.search_faqs("MRI maintenance", collection_name="missing", client=client, model=KeywordAwareFakeEncoder())
    finally:
        client.close()


def test_evaluation_calculates_hit_rate_and_writes_csv(tmp_path):
    import json

    client = QdrantClient(path=str(tmp_path / "qdrant_eval"))
    faqs_path = tmp_path / "faqs.json"
    queries_path = tmp_path / "queries.json"
    results_path = tmp_path / "results.csv"

    faqs_path.write_text(
        json.dumps([
            {"faq_id": "FAQ001", "category": "MRI", "question": "MRI", "answer": "A"},
            {"faq_id": "FAQ014", "category": "Ventilator", "question": "Vent", "answer": "B"},
            {"faq_id": "FAQ024", "category": "Ultrasound", "question": "US", "answer": "C"},
            {"faq_id": "FAQ042", "category": "SLA", "question": "AMC", "answer": "D"},
        ]),
        encoding="utf-8",
    )
    queries_path.write_text(
        json.dumps([
            {"query_id": "Q1", "query": "mri servicing", "expected_faq_id": "FAQ001"},
            {"query_id": "Q2", "query": "ventilator alarm", "expected_faq_id": "FAQ014"},
        ]),
        encoding="utf-8",
    )
    try:
        _seed_small_collection(client)
        summary = evaluate.run_evaluation(
            queries_path=queries_path,
            faqs_path=faqs_path,
            results_path=results_path,
            collection_name="unit_faqs",
            top_k=3,
            model=KeywordAwareFakeEncoder(),
            client=client,
        )
        assert summary["total_queries"] == 2
        assert summary["hits"] == 2
        assert summary["hit_rate_at_3_pct"] == 100.0
        with results_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2
        assert all(r["hit_at_3"] == "HIT" for r in rows)
    finally:
        client.close()
