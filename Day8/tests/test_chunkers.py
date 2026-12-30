"""Unit tests for fixed-size and heading-based chunkers (Day8/ingest/chunkers.py)."""

from __future__ import annotations

import pytest

from Day8.ingest.chunkers import (
    TOKEN_ENCODING_NAME,
    chunk_by_heading,
    chunk_fixed_size,
    compute_chunk_stats,
    count_tokens,
)


def _sample_records() -> list[dict]:
    para_a = " ".join(f"alpha{i}" for i in range(60))
    para_b = " ".join(f"beta{i}" for i in range(60))
    table_md = (
        "| Check | Frequency | Role |\n"
        "| --- | --- | --- |\n"
        "| Battery test | Weekly | Nurse |\n"
        "| Calibration | Annual | Biomed |"
    )
    return [
        {
            "source": "manual.pdf",
            "source_url": "https://example.org/manual.pdf",
            "page_number": 1,
            "section_heading": "1. Maintenance Basics",
            "content_type": "text",
            "extracted_text": "1. Maintenance Basics",
            "is_heading": True,
        },
        {
            "source": "manual.pdf",
            "source_url": "https://example.org/manual.pdf",
            "page_number": 1,
            "section_heading": "1. Maintenance Basics",
            "content_type": "text",
            "extracted_text": para_a,
            "is_heading": False,
        },
        {
            "source": "manual.pdf",
            "source_url": "https://example.org/manual.pdf",
            "page_number": 2,
            "section_heading": "2. Routine Checks",
            "content_type": "text",
            "extracted_text": "2. Routine Checks",
            "is_heading": True,
        },
        {
            "source": "manual.pdf",
            "source_url": "https://example.org/manual.pdf",
            "page_number": 2,
            "section_heading": "2. Routine Checks",
            "content_type": "text",
            "extracted_text": para_b,
            "is_heading": False,
        },
        {
            "source": "manual.pdf",
            "source_url": "https://example.org/manual.pdf",
            "page_number": 2,
            "section_heading": "2. Routine Checks",
            "content_type": "table",
            "extracted_text": table_md,
            "is_heading": False,
        },
    ]


def test_fixed_size_chunking_overlap_and_no_missing_content() -> None:
    records = _sample_records()
    chunks = chunk_fixed_size(records, chunk_size=120, overlap=30)

    assert len(chunks) >= 2
    assert all(c["strategy"] == "fixed" for c in chunks)
    assert all(c["source"] == "manual.pdf" for c in chunks)
    assert all(c["source_url"] == "https://example.org/manual.pdf" for c in chunks)
    assert all(c["token_count"] <= 120 for c in chunks)

    # First and last tokens from document must appear across chunks (no missing content).
    combined = " ".join(c["text"] for c in chunks)
    assert "alpha0" in combined
    assert "beta59" in combined
    assert "Calibration" in combined

    # Adjacent chunks must share overlapping text.
    overlap_words = set(chunks[0]["text"].split()) & set(chunks[1]["text"].split())
    assert len(overlap_words) > 0

    # Metadata tracks pages across boundaries.
    all_pages = sorted({p for c in chunks for p in c["page_numbers"]})
    assert all_pages == [1, 2]


def test_fixed_size_chunking_validates_arguments() -> None:
    records = _sample_records()
    with pytest.raises(ValueError):
        chunk_fixed_size(records, chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_fixed_size(records, chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_fixed_size(records, chunk_size=100, overlap=-5)


def test_heading_chunking_respects_sections_and_keeps_tables_intact() -> None:
    records = _sample_records()
    chunks = chunk_by_heading(records, max_tokens=300)

    assert len(chunks) == 2
    assert chunks[0]["strategy"] == "heading"
    assert chunks[0]["section_heading"] == "1. Maintenance Basics"
    assert "alpha0" in chunks[0]["text"]
    assert "beta0" not in chunks[0]["text"]

    assert chunks[1]["section_heading"] == "2. Routine Checks"
    assert chunks[1]["content_type"] == "mixed"
    assert "| Check | Frequency | Role |" in chunks[1]["text"]
    assert "| Calibration | Annual | Biomed |" in chunks[1]["text"]
    assert chunks[1]["page_numbers"] == [2]


def test_heading_chunking_splits_oversized_table_repeating_header() -> None:
    rows = [
        "| Device | Code | Notes |",
        "| --- | --- | --- |",
    ]
    for i in range(45):
        rows.append(f"| Equipment Item {i} | DEV-{i:03d} | Annual preventive safety verification check |")

    records = [
        {
            "source": "tables.pdf",
            "source_url": "https://example.org/tables.pdf",
            "page_number": 5,
            "section_heading": "3. Equipment Register",
            "content_type": "table",
            "extracted_text": "\n".join(rows),
            "is_heading": False,
        }
    ]

    chunks = chunk_by_heading(records, max_tokens=200)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["token_count"] <= 220
        assert "| Device | Code | Notes |" in chunk["text"]
        assert chunk["section_heading"] == "3. Equipment Register"
        assert chunk["page_number"] == 5


def test_compute_chunk_stats_uses_consistent_tokenizer() -> None:
    records = _sample_records()
    chunks = chunk_by_heading(records, max_tokens=300)
    stats = compute_chunk_stats(chunks)

    assert stats["total_chunks"] == len(chunks)
    assert stats["min_tokens"] <= stats["avg_tokens"] <= stats["max_tokens"]
    assert TOKEN_ENCODING_NAME in stats["token_counter"]
    assert count_tokens("Hello world") > 0
