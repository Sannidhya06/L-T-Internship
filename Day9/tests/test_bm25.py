"""Unit tests for BM25Okapi keyword retriever and Unicode/Tamil tokenization."""

from __future__ import annotations

import pytest

from Day9.retrieval.bm25_retriever import BM25Retriever, tokenize_text
from Day9.retrieval.chunk_loader import MetadataFilter


def _sample_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "c1",
            "chunk_index": 0,
            "source": "bed.pdf",
            "source_url": "https://example.org/bed.pdf",
            "page_number": 25,
            "page_numbers": [25, 26],
            "section_heading": "Appendix 2 – BS EN 60601-2-52:2010",
            "content_type": "mixed",
            "token_count": 120,
            "text": "Minimum height above uncompressed mattress is 220mm per BS EN 60601-2-52:2010.",
        },
        {
            "chunk_id": "c2",
            "chunk_index": 1,
            "source": "devices.pdf",
            "source_url": "https://example.org/devices.pdf",
            "page_number": 36,
            "page_numbers": [36],
            "section_heading": "10.2.1 Erasing stored data",
            "content_type": "text",
            "token_count": 90,
            "text": "Patient data must be erased to BS ISO/IEC 15408 and IS5 standards.",
        },
        {
            "chunk_id": "c3",
            "chunk_index": 2,
            "source": "tamil_note.pdf",
            "source_url": "https://example.org/tamil.pdf",
            "page_number": 1,
            "page_numbers": [1],
            "section_heading": "பராமரிப்பு",
            "content_type": "text",
            "token_count": 40,
            "text": "மருத்துவ உபகரண பராமரிப்பு மற்றும் ஆய்வு அட்டவணை",
        },
    ]


def test_tokenize_preserves_tamil_and_technical_codes() -> None:
    tokens_en = tokenize_text("BS EN 60601-2-52:2010 and MEDDEV 2.1/6")
    assert "60601-2-52:2010" in tokens_en
    assert "60601" in tokens_en
    assert "meddev" in tokens_en
    assert "2.1/6" in tokens_en

    tokens_ta = tokenize_text("மருத்துவ உபகரண பராமரிப்பு")
    assert "மருத்துவ" in tokens_ta
    assert "உபகரண" in tokens_ta
    assert "பராமரிப்பு" in tokens_ta


def test_bm25_retrieves_exact_codes_and_tamil_text() -> None:
    retriever = BM25Retriever(_sample_chunks())

    res_code = retriever.search("BS ISO/IEC 15408 IS5", top_k=2)
    assert res_code[0]["chunk_id"] == "c2"
    assert res_code[0]["bm25_rank"] == 1
    assert res_code[0]["source"] == "devices.pdf"

    res_ta = retriever.search("உபகரண பராமரிப்பு", top_k=2)
    assert res_ta[0]["chunk_id"] == "c3"


def test_bm25_metadata_filtering() -> None:
    retriever = BM25Retriever(_sample_chunks())
    flt = MetadataFilter(source="bed.pdf", page_number=25, content_type="mixed")
    hits = retriever.search("mattress height", top_k=5, metadata_filter=flt)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "c1"

    sec_hits = retriever.search(
        "stored data",
        top_k=5,
        metadata_filter=MetadataFilter(section="Erasing stored"),
    )
    assert len(sec_hits) == 1
    assert sec_hits[0]["chunk_id"] == "c2"


def test_bm25_validation_empty_query_and_empty_corpus() -> None:
    with pytest.raises(ValueError):
        BM25Retriever([])

    retriever = BM25Retriever(_sample_chunks())
    with pytest.raises(ValueError):
        retriever.search("   ")
