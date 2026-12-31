"""CLI entrypoint for the Day 8 PDF ingestion pipeline.

Pipeline: PDF -> Parse (PyMuPDF) -> Chunk (fixed | heading) -> Embed (MiniLM) -> Store (Qdrant)

Example usage:
    python -m Day8.ingest.main --strategy fixed
    python -m Day8.ingest.main --strategy heading
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from Day8.ingest.chunkers import chunk_by_heading, chunk_fixed_size, compute_chunk_stats
from Day8.ingest.embedder import DEFAULT_MODEL_NAME, embed_texts
from Day8.ingest.parser import parse_pdf_directory
from Day8.ingest.vector_store import (
    DEFAULT_STORAGE_PATH,
    collection_name_for_strategy,
    store_chunks,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PDF_DIR = BASE_DIR / "data" / "pdfs"
DEFAULT_SOURCES_PATH = BASE_DIR / "data" / "sources.json"


def run_pipeline(
    *,
    strategy: str,
    pdf_dir: Path = DEFAULT_PDF_DIR,
    sources_path: Path = DEFAULT_SOURCES_PATH,
    storage_path: Path = DEFAULT_STORAGE_PATH,
    collection_name: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    chunk_size: int = 500,
    overlap: int = 100,
    max_tokens: int = 600,
    model: Any | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Execute PDF -> Parse -> Chunk -> Embed -> Store for one chunking strategy."""
    strategy_key = strategy.strip().lower()
    target_collection = collection_name or collection_name_for_strategy(strategy_key)

    records, parse_summary = parse_pdf_directory(pdf_dir, sources_path=sources_path)

    if strategy_key == "fixed":
        chunks = chunk_fixed_size(records, chunk_size=chunk_size, overlap=overlap)
    elif strategy_key == "heading":
        chunks = chunk_by_heading(records, max_tokens=max_tokens)
    else:
        raise ValueError(f"Unsupported strategy {strategy!r}. Choose 'fixed' or 'heading'.")

    stats = compute_chunk_stats(chunks)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts, model=model, model_name=model_name)

    store_info = store_chunks(
        chunks,
        embeddings,
        collection_name=target_collection,
        model_name=model_name,
        storage_path=storage_path,
        client=client,
        recreate=True,
    )

    return {
        "strategy": strategy_key,
        "collection_name": target_collection,
        "parse_summary": parse_summary,
        "chunk_stats": stats,
        "store_info": store_info,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Day 8 PDF Ingestion Pipeline (PyMuPDF + Sentence Transformers + Qdrant)."
    )
    parser.add_argument(
        "--strategy",
        required=True,
        choices=["fixed", "heading"],
        help="Chunking strategy to run ('fixed' or 'heading').",
    )
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH)
    parser.add_argument("--storage-path", type=Path, default=DEFAULT_STORAGE_PATH)
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--chunk-size", type=int, default=500, help="Fixed strategy chunk size in tokens.")
    parser.add_argument("--overlap", type=int, default=100, help="Fixed strategy overlap in tokens.")
    parser.add_argument("--max-tokens", type=int, default=600, help="Heading strategy max chunk size in tokens.")
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON file path to save ingestion and chunk statistics.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    try:
        result = run_pipeline(
            strategy=args.strategy,
            pdf_dir=args.pdf_dir,
            sources_path=args.sources,
            storage_path=args.storage_path,
            collection_name=args.collection,
            model_name=args.model,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            max_tokens=args.max_tokens,
        )
    except Exception as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    print("=" * 72)
    print(f"DAY 8 INGESTION COMPLETE — Strategy: {result['strategy']}")
    print("=" * 72)
    print(f"Collection      : {result['collection_name']}")
    print(f"Embedding model : {result['store_info']['model_name']} ({result['store_info']['embedding_dim']} dims)")
    print(f"PDFs parsed     : {result['parse_summary']['pdf_count']}")
    for file_info in result["parse_summary"]["files"]:
        print(
            f"  - {file_info['source']}: {file_info['pages_with_content']} pages, "
            f"{file_info['records']} records, {file_info['headings_detected']} headings, "
            f"{file_info['tables_markdown']} md tables, {file_info['tables_raw_fallback']} raw tables"
        )
    stats = result["chunk_stats"]
    print(f"Token counter   : {stats['token_counter']}")
    print(f"Total chunks    : {stats['total_chunks']}")
    print(f"Avg chunk size  : {stats['avg_tokens']} tokens")
    print(f"Min chunk size  : {stats['min_tokens']} tokens")
    print(f"Max chunk size  : {stats['max_tokens']} tokens")
    print(f"Vectors stored  : {result['store_info']['vectors_stored']}")
    print("=" * 72)

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        with args.stats_out.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"Saved stats to: {args.stats_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
