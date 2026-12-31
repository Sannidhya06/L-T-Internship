"""Hybrid retriever combining BM25 + Dense retrieval via Reciprocal Rank Fusion (RRF).

Formula:
    RRF_score(doc) = sum(1 / (k + rank_i))   for each retriever list i containing doc
where ``rank_i`` is 1-indexed and ``k`` defaults to 60.

Raw BM25 scores and cosine similarity scores are never added directly.
"""

from __future__ import annotations

from typing import Any, Sequence

from Day9.retrieval.bm25_retriever import BM25Retriever
from Day9.retrieval.chunk_loader import MetadataFilter
from Day9.retrieval.dense_retriever import DenseRetriever

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: Sequence[tuple[str, Sequence[dict[str, Any]]]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Fuse multiple ranked candidate lists using Reciprocal Rank Fusion.

    Deduplicates strictly by ``chunk_id``, preserves all original metadata,
    and attaches per-retriever rank/score diagnostics alongside ``rrf_score``.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    fused: dict[str, dict[str, Any]] = {}
    rrf_scores: dict[str, float] = {}

    for source_name, candidates in ranked_lists:
        seen_in_list: set[str] = set()
        rank = 0
        for doc in candidates:
            chunk_id = str(doc.get("chunk_id", "")).strip()
            if not chunk_id or chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)
            rank += 1

            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))

            if chunk_id not in fused:
                entry = dict(doc)
                entry["bm25_rank"] = None
                entry["bm25_score"] = None
                entry["dense_rank"] = None
                entry["dense_score"] = None
                fused[chunk_id] = entry

            entry = fused[chunk_id]
            if source_name == "bm25":
                entry["bm25_rank"] = rank
                entry["bm25_score"] = doc.get("bm25_score", doc.get("score"))
            elif source_name == "dense":
                entry["dense_rank"] = rank
                entry["dense_score"] = doc.get("dense_score", doc.get("score"))

    ordered_ids = sorted(
        fused.keys(),
        key=lambda cid: (
            -rrf_scores[cid],
            min(
                fused[cid]["bm25_rank"] if fused[cid]["bm25_rank"] is not None else 10**6,
                fused[cid]["dense_rank"] if fused[cid]["dense_rank"] is not None else 10**6,
            ),
            cid,
        ),
    )

    results: list[dict[str, Any]] = []
    for final_rank, cid in enumerate(ordered_ids[:top_k], start=1):
        entry = fused[cid]
        entry["rrf_score"] = rrf_scores[cid]
        entry["rrf_rank"] = final_rank
        entry["score"] = rrf_scores[cid]
        results.append(entry)

    return results


class HybridRetriever:
    """Runs BM25 + Dense search and merges top candidates using RRF."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int = 20,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer.")

        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-``top_k`` fused candidates from BM25 and dense search."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        bm25_hits = self.bm25_retriever.search(
            cleaned,
            top_k=self.candidate_k,
            metadata_filter=metadata_filter,
        )
        dense_hits = self.dense_retriever.search(
            cleaned,
            top_k=self.candidate_k,
            metadata_filter=metadata_filter,
        )

        return reciprocal_rank_fusion(
            [("bm25", bm25_hits), ("dense", dense_hits)],
            rrf_k=self.rrf_k,
            top_k=top_k,
        )
