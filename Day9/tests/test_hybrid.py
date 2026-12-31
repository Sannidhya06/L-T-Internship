"""Unit tests for Reciprocal Rank Fusion, deduplication, and HybridRetriever."""

from __future__ import annotations

import numpy as np
import pytest
from qdrant_client import QdrantClient

from Day9.retrieval.bm25_retriever import BM25Retriever
from Day9.retrieval.chunk_loader import MetadataFilter
from Day9.retrieval.dense_retriever import DenseRetriever, build_multilingual_index
from Day9.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion


class _StubEncoder:
    _VOCAB = ["bed", "rail", "maintenance", "data", "erase", "calculator", "tamil", "பராமரிப்பு"]

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        rows = []
        for text in texts:
            low = text.lower()
            vec = np.array([1.0 if kw in low else 0.02 for kw in self._VOCAB], dtype=np.float32)
            if normalize_embeddings:
                n = np.linalg.norm(vec)
                if n > 0:
                    vec = vec / n
            rows.append(vec)
        return np.vstack(rows)


def test_rrf_score_formula_and_deduplication() -> None:
    bm25_list = [
        {"chunk_id": "A", "source": "s1.pdf", "page_number": 1, "bm25_score": 12.0},
        {"chunk_id": "B", "source": "s1.pdf", "page_number": 2, "bm25_score": 8.0},
        {"chunk_id": "A", "source": "s1.pdf", "page_number": 1, "bm25_score": 11.0},  # duplicate
    ]
    dense_list = [
        {"chunk_id": "B", "source": "s1.pdf", "page_number": 2, "dense_score": 0.91},
        {"chunk_id": "C", "source": "s2.pdf", "page_number": 3, "dense_score": 0.88},
    ]

    fused = reciprocal_rank_fusion([("bm25", bm25_list), ("dense", dense_list)], rrf_k=60, top_k=10)
    ids = [r["chunk_id"] for r in fused]
    assert len(ids) == len(set(ids)) == 3

    by_id = {r["chunk_id"]: r for r in fused}
    assert by_id["B"]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["A"]["rrf_score"] == pytest.approx(1 / 61)
    assert by_id["C"]["rrf_score"] == pytest.approx(1 / 62)
    assert fused[0]["chunk_id"] == "B"


def test_hybrid_retriever_with_in_memory_qdrant_and_filters() -> None:
    chunks = [
        {
            "chunk_id": "c1",
            "chunk_index": 0,
            "strategy": "heading",
            "source": "bed.pdf",
            "source_url": "https://example.org/bed.pdf",
            "page_number": 14,
            "page_numbers": [14],
            "section_heading": "What to avoid",
            "content_type": "text",
            "token_count": 50,
            "text": "Bed rail maintenance prevents gaps.",
        },
        {
            "chunk_id": "c2",
            "chunk_index": 1,
            "strategy": "heading",
            "source": "devices.pdf",
            "source_url": "https://example.org/devices.pdf",
            "page_number": 36,
            "page_numbers": [36],
            "section_heading": "10.2.1 Erasing stored data",
            "content_type": "text",
            "token_count": 40,
            "text": "Erase stored patient data using BS ISO/IEC 15408.",
        },
        {
            "chunk_id": "c3",
            "chunk_index": 2,
            "strategy": "heading",
            "source": "apps.pdf",
            "source_url": "https://example.org/apps.pdf",
            "page_number": 40,
            "page_numbers": [40],
            "section_heading": "Clinical calculators",
            "content_type": "text",
            "token_count": 35,
            "text": "Clinical calculator software under MEDDEV guidance.",
        },
        {
            "chunk_id": "c4",
            "chunk_index": 3,
            "strategy": "heading",
            "source": "apps.pdf",
            "source_url": "https://example.org/apps.pdf",
            "page_number": 42,
            "page_numbers": [42],
            "section_heading": "Field Safety Notices",
            "content_type": "text",
            "token_count": 30,
            "text": "Vigilance warnings sent to mobile users.",
        },
    ]
    client = QdrantClient(":memory:")
    stub = _StubEncoder()
    try:
        build_multilingual_index(
            chunks,
            model_name="stub-e5-model",
            collection_name="test_col",
            model=stub,
            client=client,
        )
        bm25 = BM25Retriever(chunks)
        dense = DenseRetriever(
            collection_name="test_col",
            model_name="stub-e5-model",
            model=stub,
            client=client,
        )
        hybrid = HybridRetriever(bm25, dense, rrf_k=60, candidate_k=20)

        hits = hybrid.search("erase data 15408", top_k=20)
        assert hits[0]["chunk_id"] == "c2"
        assert hits[0]["source"] == "devices.pdf"
        assert hits[0]["bm25_rank"] == 1
        assert hits[0]["dense_rank"] == 1

        filtered = hybrid.search("bed rail", top_k=5, metadata_filter=MetadataFilter(source="devices.pdf"))
        assert all(r["source"] == "devices.pdf" for r in filtered)
    finally:
        client.close()
