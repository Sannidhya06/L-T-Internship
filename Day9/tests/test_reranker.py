"""Unit tests for MultilingualReranker and fallback behavior."""

from __future__ import annotations

import pytest

from Day9.retrieval.reranker import MultilingualReranker


class _FakeCrossEncoder:
    """Scores pairs higher when query-doc overlap or exact code appears."""

    def predict(self, pairs, batch_size=8, show_progress_bar=False):
        scores = []
        for query, doc in pairs:
            q_terms = set(query.lower().split())
            d_terms = set(doc.lower().split())
            overlap = len(q_terms & d_terms)
            scores.append(float(overlap) + (0.5 if "15408" in doc else 0.0))
        return scores


def test_reranker_reorders_and_returns_top_5_preserving_metadata() -> None:
    candidates = [
        {
            "chunk_id": f"c{i}",
            "source": "doc.pdf",
            "page_number": i,
            "section_heading": f"Section {i}",
            "text": "irrelevant filler words" if i != 6 else "erase stored data 15408 standard",
        }
        for i in range(1, 8)
    ]

    reranker = MultilingualReranker(model=_FakeCrossEncoder())
    top5 = reranker.rerank("erase data 15408", candidates, top_k=5)

    assert len(top5) == 5
    assert top5[0]["chunk_id"] == "c6"
    assert top5[0]["rerank_rank"] == 1
    assert top5[0]["reranker_used"] is True
    assert top5[0]["source"] == "doc.pdf"
    assert top5[0]["page_number"] == 6
    assert top5[0]["section_heading"] == "Section 6"


def test_reranker_empty_inputs_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    reranker = MultilingualReranker(model=_FakeCrossEncoder())
    assert reranker.rerank("valid query", [], top_k=5) == []
    with pytest.raises(ValueError):
        reranker.rerank("   ", [{"chunk_id": "c1", "text": "abc"}])

    def _boom(*args, **kwargs):
        raise RuntimeError("offline model unavailable")

    monkeypatch.setattr("Day9.retrieval.reranker.load_cross_encoder", _boom)
    fallback_reranker = MultilingualReranker(model_name="unavailable/model", allow_fallback=True)
    cands = [{"chunk_id": "c1", "text": "first"}, {"chunk_id": "c2", "text": "second"}]
    out = fallback_reranker.rerank("test", cands, top_k=2)

    assert [x["chunk_id"] for x in out] == ["c1", "c2"]
    assert all(x["reranker_used"] is False for x in out)
    assert fallback_reranker.fallback_reason is not None
