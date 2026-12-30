"""Retrieval evaluation comparing fixed-size vs. heading-based chunking.

Runs the exact same 10 evaluation questions against both Qdrant collections
(``day8_chunks_fixed`` and ``day8_chunks_heading``), computes hit-rate@3, and
writes detailed results to ``Day8/evaluation/results.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from Day8.ingest.chunkers import TOKEN_ENCODING_NAME
from Day8.ingest.embedder import DEFAULT_MODEL_NAME, load_embedding_model
from Day8.ingest.vector_store import (
    COLLECTION_BY_STRATEGY,
    DEFAULT_STORAGE_PATH,
    open_qdrant_client,
    search_chunks,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = BASE_DIR / "evaluation" / "questions.json"
DEFAULT_RESULTS_CSV = BASE_DIR / "evaluation" / "results.csv"

RESULT_COLUMNS = [
    "strategy",
    "question_id",
    "question",
    "expected_source",
    "expected_page",
    "expected_section",
    "hit_at_3",
    "hit_rank",
    "match_reason",
    "top3_sources",
    "top3_pages",
    "top3_sections",
    "top3_scores",
]


def _normalize_heading(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace for section matching."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return cleaned


def load_questions(questions_path: Path = DEFAULT_QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Load and validate evaluation questions JSON."""
    if not questions_path.exists():
        raise FileNotFoundError(f"Evaluation questions file not found: {questions_path}")

    with questions_path.open("r", encoding="utf-8") as fh:
        questions = json.load(fh)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation questions file must be a non-empty JSON list.")

    required_keys = {"question_id", "question", "expected_source", "expected_page", "expected_section"}
    seen_ids: set[str] = set()
    for idx, item in enumerate(questions, start=1):
        if not isinstance(item, dict) or not required_keys.issubset(item.keys()):
            raise ValueError(f"Question #{idx} missing required keys: {sorted(required_keys)}")
        qid = str(item["question_id"]).strip()
        if not qid or qid in seen_ids:
            raise ValueError(f"Duplicate or empty question_id: {qid!r}")
        seen_ids.add(qid)
        if int(item["expected_page"]) <= 0:
            raise ValueError(f"Question {qid} has invalid expected_page: {item['expected_page']}")
    return questions


def is_chunk_match(chunk: dict[str, Any], question_item: dict[str, Any]) -> tuple[bool, str]:
    """Check whether a retrieved chunk satisfies the hit-rate@3 criterion.

    Criterion: chunk matches ``expected_source`` AND matches either the
    ``expected_page`` (including spanned ``page_numbers``) OR the
    ``expected_section`` heading (normalized match, ignoring generic fallback
    headings such as ``Document Overview``).
    """
    expected_source = str(question_item["expected_source"]).strip()
    expected_page = int(question_item["expected_page"])
    expected_section = str(question_item["expected_section"]).strip()

    if str(chunk.get("source", "")).strip() != expected_source:
        return False, ""

    chunk_pages = set(int(p) for p in chunk.get("page_numbers", []) if int(p) > 0)
    primary_page = int(chunk.get("page_number", 0))
    if primary_page > 0:
        chunk_pages.add(primary_page)
    page_hit = expected_page in chunk_pages

    norm_expected = _normalize_heading(expected_section)
    norm_actual = _normalize_heading(str(chunk.get("section_heading", "")))
    section_hit = False
    if norm_expected and norm_actual and norm_actual != "document overview":
        section_hit = (
            norm_expected == norm_actual
            or norm_expected in norm_actual
            or norm_actual in norm_expected
        )

    if page_hit and section_hit:
        return True, "source+page+section"
    if page_hit:
        return True, "source+page"
    if section_hit:
        return True, "source+section"
    return False, ""


def get_collection_chunk_stats(client: QdrantClient, collection_name: str) -> dict[str, Any]:
    """Compute actual chunk token statistics directly from stored Qdrant payloads."""
    if not client.collection_exists(collection_name):
        raise RuntimeError(f"Collection {collection_name!r} does not exist.")

    token_counts: list[int] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=["token_count"],
            with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            token_counts.append(int(payload.get("token_count", 0)))
        if offset is None:
            break

    if not token_counts:
        return {
            "total_chunks": 0,
            "avg_tokens": 0.0,
            "min_tokens": 0,
            "max_tokens": 0,
            "token_counter": f"tiktoken ({TOKEN_ENCODING_NAME})",
        }

    return {
        "total_chunks": len(token_counts),
        "avg_tokens": round(sum(token_counts) / len(token_counts), 2),
        "min_tokens": min(token_counts),
        "max_tokens": max(token_counts),
        "token_counter": f"tiktoken ({TOKEN_ENCODING_NAME})",
    }


def evaluate_strategy(
    *,
    strategy: str,
    questions: list[dict[str, Any]],
    collection_name: str,
    top_k: int = 3,
    model_name: str = DEFAULT_MODEL_NAME,
    storage_path: Path = DEFAULT_STORAGE_PATH,
    model: Any | None = None,
    client: QdrantClient | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one chunking strategy over ``questions`` and return rows + summary."""
    owns_client = client is None
    db_client = client if client is not None else open_qdrant_client(storage_path)
    encoder = model if model is not None else load_embedding_model(model_name)

    rows: list[dict[str, Any]] = []
    hits = 0

    try:
        chunk_stats = get_collection_chunk_stats(db_client, collection_name)
        for item in questions:
            matches = search_chunks(
                str(item["question"]),
                collection_name=collection_name,
                top_k=top_k,
                model_name=model_name,
                storage_path=storage_path,
                model=encoder,
                client=db_client,
            )

            hit_rank = ""
            match_reason = ""
            is_hit = False
            for rank, chunk in enumerate(matches, start=1):
                matched, reason = is_chunk_match(chunk, item)
                if matched:
                    is_hit = True
                    hit_rank = str(rank)
                    match_reason = reason
                    break

            hits += int(is_hit)
            rows.append(
                {
                    "strategy": strategy,
                    "question_id": str(item["question_id"]),
                    "question": str(item["question"]),
                    "expected_source": str(item["expected_source"]),
                    "expected_page": int(item["expected_page"]),
                    "expected_section": str(item["expected_section"]),
                    "hit_at_3": "HIT" if is_hit else "MISS",
                    "hit_rank": hit_rank,
                    "match_reason": match_reason,
                    "top3_sources": " | ".join(m["source"] for m in matches),
                    "top3_pages": " | ".join(
                        ",".join(str(p) for p in (m.get("page_numbers") or [m["page_number"]]))
                        for m in matches
                    ),
                    "top3_sections": " | ".join(m["section_heading"] for m in matches),
                    "top3_scores": " | ".join(f"{m['score']:.4f}" for m in matches),
                }
            )
    finally:
        if owns_client:
            db_client.close()

    total = len(questions)
    summary = {
        "strategy": strategy,
        "collection_name": collection_name,
        "hits": hits,
        "total_questions": total,
        "hit_rate_at_3": round((hits / total) * 100.0, 2) if total else 0.0,
        **chunk_stats,
    }
    return rows, summary


def run_evaluation(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    results_csv: Path = DEFAULT_RESULTS_CSV,
    storage_path: Path = DEFAULT_STORAGE_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    strategies: list[str] | None = None,
    top_k: int = 3,
    model: Any | None = None,
    client: QdrantClient | None = None,
) -> dict[str, Any]:
    """Evaluate selected strategies on the shared 10 questions and write CSV."""
    questions = load_questions(questions_path)
    target_strategies = strategies or ["fixed", "heading"]

    owns_client = client is None
    db_client = client if client is not None else open_qdrant_client(storage_path)
    encoder = model if model is not None else load_embedding_model(model_name)

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    try:
        for strategy in target_strategies:
            collection_name = COLLECTION_BY_STRATEGY[strategy]
            rows, summary = evaluate_strategy(
                strategy=strategy,
                questions=questions,
                collection_name=collection_name,
                top_k=top_k,
                model_name=model_name,
                storage_path=storage_path,
                model=encoder,
                client=db_client,
            )
            all_rows.extend(rows)
            summaries.append(summary)
    finally:
        if owns_client:
            db_client.close()

    results_csv.parent.mkdir(parents=True, exist_ok=True)
    with results_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    return {
        "results_csv": str(results_csv),
        "model_name": model_name,
        "top_k": top_k,
        "summaries": summaries,
        "rows": all_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Day 8 chunking strategies with hit-rate@3.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--storage-path", type=Path, default=DEFAULT_STORAGE_PATH)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_evaluation(
        questions_path=args.questions,
        results_csv=args.results_csv,
        storage_path=args.storage_path,
        model_name=args.model,
        top_k=args.top_k,
    )

    print("=" * 84)
    print(f"DAY 8 RETRIEVAL EVALUATION (top-{report['top_k']} | model: {report['model_name']})")
    print("=" * 84)
    for row in report["rows"]:
        print(
            f"[{row['strategy']:7s}] {row['question_id']} | {row['hit_at_3']:4s} "
            f"(rank={row['hit_rank'] or '-'}, {row['match_reason'] or 'no match'}) | "
            f"Expected: {row['expected_source']} p.{row['expected_page']} [{row['expected_section']}]"
        )
    print("-" * 84)
    print(
        f"{'Strategy':<12} | {'Chunks':>6} | {'Avg tok':>7} | {'Min':>4} | {'Max':>4} | {'Hits':>6} | {'Hit-rate@3':>10}"
    )
    print("-" * 84)
    for s in report["summaries"]:
        print(
            f"{s['strategy']:<12} | {s['total_chunks']:>6} | {s['avg_tokens']:>7.2f} | "
            f"{s['min_tokens']:>4} | {s['max_tokens']:>4} | {s['hits']:>2}/{s['total_questions']:<3} | "
            f"{s['hit_rate_at_3']:>9.1f}%"
        )
    print("-" * 84)
    print(f"Saved CSV results to: {report['results_csv']}")

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_out.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"Saved JSON summary to: {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
