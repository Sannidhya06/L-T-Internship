"""Multilingual cross-encoder reranker for hybrid retrieval candidates.

Default model: ``Alibaba-NLP/gte-multilingual-reranker-base``
- Documented support for 70+ languages including Tamil (``ta``) and English (``en``).
- ~306M parameters (encoder-only), practical on local CPU with ``max_length=512``.
- Note: Unlike ``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`` (which covers 14
  languages and excludes Tamil), mGTE explicitly lists Tamil in its supported
  language set.

If loading the cross-encoder fails (e.g., offline without cached weights), a
clearly flagged fallback preserves candidate RRF order with
``reranker_used=False`` instead of silently claiming reranking occurred.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "Alibaba-NLP/gte-multilingual-reranker-base"


def load_cross_encoder(
    model_name: str = DEFAULT_RERANKER_MODEL,
    *,
    device: str = "cpu",
    max_length: int = 512,
    trust_remote_code: bool = True,
) -> Any:
    """Load a Sentence Transformers ``CrossEncoder`` model.

    Uses ``torch.float32`` explicitly on CPU to avoid slow fp16 emulation on
    x86 CPUs.
    """
    import torch
    from sentence_transformers import CrossEncoder

    model_kwargs = {"dtype": torch.float32} if device == "cpu" else None
    return CrossEncoder(
        model_name,
        device=device,
        max_length=max_length,
        trust_remote_code=trust_remote_code,
        model_kwargs=model_kwargs,
    )


class MultilingualReranker:
    """Scores ``(query, candidate_text)`` pairs and returns top-``top_k`` reranked chunks."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 8,
        model: Any | None = None,
        allow_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.allow_fallback = allow_fallback
        self._model = model
        self.fallback_reason: str | None = None

    def _get_model(self) -> Any | None:
        if self._model is not None:
            return self._model
        try:
            self._model = load_cross_encoder(
                self.model_name,
                device=self.device,
                max_length=self.max_length,
                trust_remote_code=True,
            )
            self.fallback_reason = None
            return self._model
        except Exception as exc:
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            if not self.allow_fallback:
                raise
            logger.warning(
                "Cross-encoder %s unavailable (%s); falling back to RRF ordering.",
                self.model_name,
                self.fallback_reason,
            )
            return None

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Rerank candidate chunks for ``query`` and return the top-``top_k``."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not candidates:
            return []

        model = self._get_model()
        if model is None:
            fallback_results: list[dict[str, Any]] = []
            for rank, doc in enumerate(candidates[:top_k], start=1):
                item = dict(doc)
                item["rerank_score"] = None
                item["rerank_rank"] = rank
                item["reranker_used"] = False
                item["reranker_model"] = self.model_name
                fallback_results.append(item)
            return fallback_results

        pairs = [[cleaned, str(doc.get("text", ""))] for doc in candidates]
        raw_scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scores = [float(s) for s in raw_scores]

        scored_pairs = sorted(
            zip(candidates, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for rank, (doc, rel_score) in enumerate(scored_pairs[:top_k], start=1):
            item = dict(doc)
            item["rerank_score"] = rel_score
            item["rerank_rank"] = rank
            item["reranker_used"] = True
            item["reranker_model"] = self.model_name
            item["score"] = rel_score
            results.append(item)

        return results
