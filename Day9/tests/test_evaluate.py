"""Unit tests for Day 9 evaluation helpers and mixed_queries.json integrity."""

from __future__ import annotations

from pathlib import Path

from Day9.evaluation.evaluate import (
    DEFAULT_QUERIES_PATH,
    check_chunk_relevance,
    load_mixed_queries,
    score_method_on_queries,
)


def test_mixed_queries_file_has_10_valid_entries_across_languages() -> None:
    queries = load_mixed_queries(DEFAULT_QUERIES_PATH)
    assert len(queries) == 10
    languages = {q["language"] for q in queries}
    assert {"English", "Tamil", "mixed"}.issubset(languages)


def test_check_chunk_relevance_exact_and_metadata_matches() -> None:
    q = {
        "query_id": "MQ02",
        "expected_source": "bed.pdf",
        "expected_page": 25,
        "expected_section": "Appendix 2",
        "relevant_chunk_ids": ["heading::bed.pdf::54"],
    }

    assert check_chunk_relevance({"chunk_id": "heading::bed.pdf::54"}, q) == (True, "exact_chunk_id")
    assert check_chunk_relevance(
        {"chunk_id": "other", "source": "bed.pdf", "page_number": 25, "page_numbers": [25], "section_heading": "Appendix 2"},
        q,
    ) == (True, "source+page+section")
    assert check_chunk_relevance(
        {"chunk_id": "other", "source": "wrong.pdf", "page_number": 25, "page_numbers": [25], "section_heading": "Appendix 2"},
        q,
    ) == (False, "")


def test_score_method_on_queries_computes_metrics() -> None:
    queries = [
        {
            "query_id": "Q1",
            "query": "test one",
            "language": "English",
            "expected_source": "a.pdf",
            "expected_page": 1,
            "expected_section": "Intro",
            "relevant_chunk_ids": ["c1"],
        },
        {
            "query_id": "Q2",
            "query": "test two",
            "language": "Tamil",
            "expected_source": "b.pdf",
            "expected_page": 2,
            "expected_section": "Safety",
            "relevant_chunk_ids": ["c2"],
        },
    ]

    def _mock_retrieve(query: str):
        if "one" in query:
            return [{"chunk_id": "c1", "source": "a.pdf", "page_number": 1, "section_heading": "Intro", "score": 0.9}]
        return [{"chunk_id": "c99", "source": "z.pdf", "page_number": 9, "section_heading": "Other", "score": 0.2}]

    rows, summary = score_method_on_queries("mock", queries, _mock_retrieve, eval_k=3)
    assert len(rows) == 2
    assert summary["hits"] == 1
    assert summary["total_queries"] == 2
    assert summary["hit_rate_at_3"] == 50.0
    assert summary["by_language"] == {"English": "1/1", "Tamil": "0/1"}
