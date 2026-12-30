"""Unit tests for FAQ dataset integrity, embedding validation, and Qdrant persistence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

DAY6_DIR = Path(__file__).resolve().parent.parent
if str(DAY6_DIR) not in sys.path:
    sys.path.insert(0, str(DAY6_DIR))

import embed  # noqa: E402
import evaluate  # noqa: E402


class FakeEncoder:
    """Deterministic lightweight encoder for isolated unit testing."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls = 0

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        self.calls += 1
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts, start=1):
            vec = [0.0] * self.dim
            vec[idx % self.dim] = 1.0
            vec[(len(text) + idx) % self.dim] += 0.5
            if normalize_embeddings:
                norm = sum(x * x for x in vec) ** 0.5
                vec = [x / norm for x in vec]
            vectors.append(vec)
        return vectors


def test_faqs_dataset_has_50_unique_valid_entries():
    faqs = embed.load_faqs()
    assert len(faqs) == 50
    ids = [f["faq_id"] for f in faqs]
    assert len(set(ids)) == 50
    assert ids[0] == "FAQ001" and ids[-1] == "FAQ050"
    for item in faqs:
        assert item["question"].strip()
        assert item["answer"].strip()
        assert item["category"].strip()


def test_test_queries_has_10_valid_entries():
    queries = evaluate.load_test_queries()
    assert len(queries) == 10
    qids = {q["query_id"] for q in queries}
    assert len(qids) == 10


def test_embed_and_store_persists_50_vectors_and_skips_unchanged_rebuild(tmp_path):
    encoder = FakeEncoder(dim=8)
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        first = embed.embed_and_store(
            collection_name="test_faqs",
            model_name="fake-model-v1",
            model=encoder,
            client=client,
        )
        assert first["faqs_processed"] == 50
        assert first["embedding_dim"] == 8
        assert first["vectors_stored"] == 50
        assert first["skipped_recompute"] is False
        assert encoder.calls == 1

        # Second call with same dataset/model should skip recomputing embeddings.
        second = embed.embed_and_store(
            collection_name="test_faqs",
            model_name="fake-model-v1",
            model=encoder,
            client=client,
        )
        assert second["skipped_recompute"] is True
        assert encoder.calls == 1
    finally:
        client.close()


def test_embed_rejects_inconsistent_vector_dimensions(tmp_path):
    class BadEncoder:
        def encode(self, texts, normalize_embeddings=True):
            return [[0.1, 0.2] if i == 0 else [0.1, 0.2, 0.3] for i in range(len(texts))]

    client = QdrantClient(path=str(tmp_path / "qdrant_bad"))
    try:
        with pytest.raises(ValueError, match="Inconsistent"):
            embed.embed_and_store(
                collection_name="bad_faqs",
                model_name="bad-model",
                model=BadEncoder(),
                client=client,
            )
    finally:
        client.close()
