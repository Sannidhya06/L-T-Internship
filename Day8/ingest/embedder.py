"""Embedding utilities reusing Day 6's local Sentence Transformers model.

Default model: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions, local CPU/GPU,
no paid APIs or external LLM calls required).
"""

from __future__ import annotations

from typing import Any, Sequence

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    """Load the local SentenceTransformer model used in Day 6."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_texts(
    texts: Sequence[str],
    *,
    model: Any | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
) -> list[list[float]]:
    """Generate L2-normalized embedding vectors for a sequence of texts.

    Returns an empty list if ``texts`` is empty. Accepts an injected ``model``
    for reuse across multiple calls or lightweight unit testing.
    """
    if not texts:
        return []

    encoder = model if model is not None else load_embedding_model(model_name)
    encoded = encoder.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors: list[list[float]] = []
    for vec in encoded:
        vectors.append(vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec])
    return vectors


def embed_query(
    query: str,
    *,
    model: Any | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[float]:
    """Embed a single natural-language query string."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Search query cannot be empty.")
    return embed_texts([cleaned], model=model, model_name=model_name)[0]
