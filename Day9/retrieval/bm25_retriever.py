"""BM25Okapi keyword retriever for exact codes, terms, and metadata filtering.

Tokenizer notes:
- Python's ``\\w+`` drops Tamil combining vowel signs/virama marks (Unicode
  categories ``Mc``/``Mn`` in ``U+0B80..U+0BFF``). The regex below preserves
  complete Tamil words alongside English words, numbers, and technical codes
  such as ``60601-2-52:2010``, ``MEDDEV``, ``2.1/6``, and ``8.1.1``.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from rank_bm25 import BM25Okapi

from Day9.retrieval.chunk_loader import MetadataFilter

# Matches full words in Latin/digits/Tamil plus hyphenated/dotted/slashed codes.
_TOKEN_RE = re.compile(r"[\w\u0B80-\u0BFF]+(?:[-./:][\w\u0B80-\u0BFF]+)*", re.UNICODE)
_SUBPART_SPLIT_RE = re.compile(r"[-./:]")


def tokenize_text(text: str) -> list[str]:
    """Tokenize text consistently for both BM25 indexing and querying.

    Keeps full technical identifiers (e.g. ``bs-en-60601-2-52`` or ``2.1/6``)
    and also emits their alphanumeric subparts so partial queries match too.
    """
    if not text:
        return []

    lowered = text.lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(lowered):
        tokens.append(match)
        if _SUBPART_SPLIT_RE.search(match):
            for part in _SUBPART_SPLIT_RE.split(match):
                if part and part != match:
                    tokens.append(part)
    return tokens


class BM25Retriever:
    """In-memory ``BM25Okapi`` retriever built over existing Day 8 chunks."""

    def __init__(self, chunks: Sequence[dict[str, Any]]) -> None:
        if not chunks:
            raise ValueError("Cannot build BM25 index from an empty chunk list.")

        self.chunks: list[dict[str, Any]] = [dict(chunk) for chunk in chunks]
        self._corpus_texts: list[str] = [
            f"{chunk.get('section_heading', '')} {chunk.get('text', '')}".strip()
            for chunk in self.chunks
        ]
        self._tokenized_corpus: list[list[str]] = [
            tokenize_text(doc_text) for doc_text in self._corpus_texts
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the top-``top_k`` chunks ranked by BM25Okapi score."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_tokens = tokenize_text(cleaned_query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            chunk = self.chunks[idx]
            if metadata_filter is not None and not metadata_filter.matches(chunk):
                continue

            item = dict(chunk)
            item["bm25_score"] = float(scores[idx])
            item["bm25_rank"] = len(results) + 1
            item["score"] = float(scores[idx])
            results.append(item)
            if len(results) >= top_k:
                break

        return results
