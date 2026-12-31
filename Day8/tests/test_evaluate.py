"""Unit tests for Day 8 retrieval evaluation (Day8/evaluation/evaluate.py)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from Day8.evaluation.evaluate import is_chunk_match, load_questions, run_evaluation
from Day8.ingest.vector_store import COLLECTION_BY_STRATEGY, store_chunks


class _KeywordStubModel:
    """Deterministic local stub encoder for fast, network-free unit tests."""

    _VOCAB = ["maintenance", "bed", "rails", "software", "incident", "device"]

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        vectors = []
        for text in texts:
            low = text.lower()
            vec = np.array([1.0 if kw in low else 0.05 for kw in self._VOCAB], dtype=np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors)


def test_is_chunk_match_rules() -> None:
    q = {
        "question_id": "Q01",
        "question": "How are bed rails assessed?",
        "expected_source": "bed.pdf",
        "expected_page": 10,
        "expected_section": "Risk assessment",
    }

    # Source + page + section
    assert is_chunk_match(
        {"source": "bed.pdf", "page_number": 10, "page_numbers": [10], "section_heading": "Risk assessment"},
        q,
    ) == (True, "source+page+section")

    # Source + spanned page
    assert is_chunk_match(
        {"source": "bed.pdf", "page_number": 9, "page_numbers": [9, 10], "section_heading": "Other"},
        q,
    ) == (True, "source+page")

    # Source + section only
    assert is_chunk_match(
        {"source": "bed.pdf", "page_number": 11, "page_numbers": [11], "section_heading": "4. Risk assessment overview"},
        q,
    ) == (True, "source+section")

    # Wrong source must be a miss even with same page & heading
    assert is_chunk_match(
        {"source": "other.pdf", "page_number": 10, "page_numbers": [10], "section_heading": "Risk assessment"},
        q,
    ) == (False, "")

    # Generic fallback heading should not count as section match
    assert is_chunk_match(
        {"source": "bed.pdf", "page_number": 2, "page_numbers": [2], "section_heading": "Document Overview"},
        q,
    ) == (False, "")


def test_load_questions_validation(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(
        json.dumps([{"question_id": "Q01", "question": "Missing fields?"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_questions(bad_file)


def test_run_evaluation_computes_hit_rate_and_writes_csv(tmp_path: Path) -> None:
    questions_path = tmp_path / "questions.json"
    results_csv = tmp_path / "results.csv"

    questions = [
        {
            "question_id": "Q01",
            "question": "How do hospitals plan maintenance for a device?",
            "expected_source": "m.pdf",
            "expected_page": 4,
            "expected_section": "Maintenance",
        },
        {
            "question_id": "Q02",
            "question": "What triggers an adverse incident report?",
            "expected_source": "missing.pdf",
            "expected_page": 99,
            "expected_section": "Unmatched Section",
        },
    ]
    questions_path.write_text(json.dumps(questions), encoding="utf-8")

    stub_model = _KeywordStubModel()
    client = QdrantClient(":memory:")
    try:
        chunks = [
            {
                "chunk_id": "c1",
                "chunk_index": 0,
                "strategy": "fixed",
                "source": "m.pdf",
                "source_url": "https://example.org/m.pdf",
                "page_number": 4,
                "page_numbers": [4],
                "section_heading": "Maintenance",
                "content_type": "text",
                "token_count": 120,
                "text": "Planned maintenance keeps every medical device safe.",
            },
            {
                "chunk_id": "c2",
                "chunk_index": 1,
                "strategy": "fixed",
                "source": "b.pdf",
                "source_url": "https://example.org/b.pdf",
                "page_number": 2,
                "page_numbers": [2],
                "section_heading": "Bed rails",
                "content_type": "text",
                "token_count": 80,
                "text": "Inspect bed rails carefully before patient use.",
            },
        ]
        vecs = stub_model.encode([c["text"] for c in chunks]).tolist()
        store_chunks(
            chunks,
            vecs,
            collection_name=COLLECTION_BY_STRATEGY["fixed"],
            client=client,
        )

        report = run_evaluation(
            questions_path=questions_path,
            results_csv=results_csv,
            strategies=["fixed"],
            model=stub_model,
            client=client,
        )

        assert len(report["summaries"]) == 1
        summary = report["summaries"][0]
        assert summary["hits"] == 1
        assert summary["total_questions"] == 2
        assert summary["hit_rate_at_3"] == 50.0
        assert summary["total_chunks"] == 2
        assert summary["avg_tokens"] == 100.0
        assert summary["min_tokens"] == 80
        assert summary["max_tokens"] == 120

        assert results_csv.exists()
        with results_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2
        assert rows[0]["hit_at_3"] == "HIT"
        assert rows[1]["hit_at_3"] == "MISS"
    finally:
        client.close()
