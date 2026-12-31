"""3-way retrieval benchmark for Day 9: Baseline Dense vs. Hybrid RRF vs. Hybrid + Reranking.

Evaluates the exact same 10 mixed Tamil/English queries across:
  A. Baseline dense retrieval (Day 8 existing ``all-MiniLM-L6-v2``) — top-3 hit-rate@3
  B. Hybrid retrieval (BM25Okapi + ``multilingual-e5-small`` + RRF k=60) — top-20 fused, top-3 hit-rate@3
  C. Hybrid + Cross-Encoder (``Alibaba-NLP/gte-multilingual-reranker-base``) — top-20 -> top-5, top-3 hit-rate@3

Also logs diagnostic ablation runs (BM25-only and Multilingual Dense-only) to
the console and JSON summary so gains from multilingual embeddings, lexical
fusion, and reranking are transparently separated.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any

from Day8.ingest.embedder import DEFAULT_MODEL_NAME as DAY8_MODEL_NAME
from Day8.ingest.vector_store import DEFAULT_STORAGE_PATH as DAY8_STORAGE_PATH
from Day9.retrieval.bm25_retriever import BM25Retriever
from Day9.retrieval.chunk_loader import DEFAULT_DAY8_COLLECTION, load_chunks_from_qdrant
from Day9.retrieval.dense_retriever import (
    DEFAULT_DAY9_COLLECTION,
    DEFAULT_DAY9_STORAGE_PATH,
    DEFAULT_MULTILINGUAL_MODEL_NAME,
    DenseRetriever,
    build_multilingual_index,
)
from Day9.retrieval.hybrid_retriever import DEFAULT_RRF_K, HybridRetriever
from Day9.retrieval.reranker import DEFAULT_RERANKER_MODEL, MultilingualReranker

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QUERIES_PATH = BASE_DIR / "evaluation" / "mixed_queries.json"
DEFAULT_RESULTS_CSV = BASE_DIR / "evaluation" / "results.csv"

RESULT_COLUMNS = [
    "method",
    "query_id",
    "language",
    "query",
    "expected_source",
    "expected_page",
    "expected_section",
    "hit_at_3",
    "hit_rank",
    "match_reason",
    "latency_ms",
    "top3_chunk_ids",
    "top3_sources",
    "top3_pages",
    "top3_sections",
    "top3_scores",
]


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_mixed_queries(queries_path: Path = DEFAULT_QUERIES_PATH) -> list[dict[str, Any]]:
    """Load and validate the 10 mixed Tamil/English evaluation queries."""
    if not queries_path.exists():
        raise FileNotFoundError(f"Mixed queries file not found: {queries_path}")

    with queries_path.open("r", encoding="utf-8") as fh:
        queries = json.load(fh)

    if not isinstance(queries, list) or not queries:
        raise ValueError("Mixed queries file must contain a non-empty JSON list.")

    required = {
        "query_id",
        "query",
        "language",
        "expected_source",
        "expected_page",
        "expected_section",
        "relevant_chunk_ids",
    }
    seen_ids: set[str] = set()
    for idx, item in enumerate(queries, start=1):
        if not isinstance(item, dict) or not required.issubset(item.keys()):
            raise ValueError(f"Query #{idx} missing required keys: {sorted(required)}")
        qid = str(item["query_id"]).strip()
        if not qid or qid in seen_ids:
            raise ValueError(f"Duplicate or empty query_id: {qid!r}")
        seen_ids.add(qid)
    return queries


def check_chunk_relevance(chunk: dict[str, Any], query_item: dict[str, Any]) -> tuple[bool, str]:
    """Return ``(is_hit, reason)`` for a single retrieved chunk against ground truth."""
    relevant_ids = {str(cid) for cid in query_item.get("relevant_chunk_ids", [])}
    chunk_id = str(chunk.get("chunk_id", ""))
    if chunk_id and chunk_id in relevant_ids:
        return True, "exact_chunk_id"

    expected_source = str(query_item["expected_source"]).strip()
    if str(chunk.get("source", "")).strip() != expected_source:
        return False, ""

    expected_page = int(query_item["expected_page"])
    chunk_pages = {int(p) for p in chunk.get("page_numbers", []) if int(p) > 0}
    primary_page = int(chunk.get("page_number", 0))
    if primary_page > 0:
        chunk_pages.add(primary_page)
    page_hit = expected_page in chunk_pages

    norm_exp = _normalize_text(str(query_item["expected_section"]))
    norm_act = _normalize_text(str(chunk.get("section_heading", "")))
    sec_hit = False
    if norm_exp and norm_act and norm_act != "document overview":
        sec_hit = norm_exp == norm_act or norm_exp in norm_act or norm_act in norm_exp

    if page_hit and sec_hit:
        return True, "source+page+section"
    if page_hit:
        return True, "source+page"
    if sec_hit:
        return True, "source+section"
    return False, ""


def score_method_on_queries(
    method_name: str,
    queries: list[dict[str, Any]],
    retrieve_fn: Any,
    *,
    eval_k: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``retrieve_fn(query_text)`` over all queries and compute hit-rate@3 + latency."""
    rows: list[dict[str, Any]] = []
    hits = 0
    latencies: list[float] = []
    by_language: dict[str, list[int]] = {}

    for item in queries:
        t0 = time.perf_counter()
        results = retrieve_fn(str(item["question"] if "question" in item else item["query"]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        top_eval = results[:eval_k]
        is_hit = False
        hit_rank = ""
        match_reason = ""
        for rank, chunk in enumerate(top_eval, start=1):
            matched, reason = check_chunk_relevance(chunk, item)
            if matched:
                is_hit = True
                hit_rank = str(rank)
                match_reason = reason
                break

        hits += int(is_hit)
        lang = str(item["language"])
        by_language.setdefault(lang, []).append(int(is_hit))

        rows.append(
            {
                "method": method_name,
                "query_id": str(item["query_id"]),
                "language": lang,
                "query": str(item["query"]),
                "expected_source": str(item["expected_source"]),
                "expected_page": int(item["expected_page"]),
                "expected_section": str(item["expected_section"]),
                "hit_at_3": "HIT" if is_hit else "MISS",
                "hit_rank": hit_rank,
                "match_reason": match_reason,
                "latency_ms": f"{elapsed_ms:.1f}",
                "top3_chunk_ids": " | ".join(str(c.get("chunk_id", "")) for c in top_eval),
                "top3_sources": " | ".join(str(c.get("source", "")) for c in top_eval),
                "top3_pages": " | ".join(
                    ",".join(str(p) for p in (c.get("page_numbers") or [c.get("page_number", 0)]))
                    for c in top_eval
                ),
                "top3_sections": " | ".join(str(c.get("section_heading", "")) for c in top_eval),
                "top3_scores": " | ".join(f"{float(c.get('score', 0.0)):.4f}" for c in top_eval),
            }
        )

    total = len(queries)
    lang_breakdown = {
        lang: f"{sum(vals)}/{len(vals)}" for lang, vals in sorted(by_language.items())
    }
    summary = {
        "method": method_name,
        "hits": hits,
        "total_queries": total,
        "hit_rate_at_3": round((hits / total) * 100.0, 2) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "by_language": lang_breakdown,
    }
    return rows, summary


def ensure_multilingual_index(
    chunks: list[dict[str, Any]],
    *,
    model_name: str = DEFAULT_MULTILINGUAL_MODEL_NAME,
    storage_path: Path = DEFAULT_DAY9_STORAGE_PATH,
    collection_name: str = DEFAULT_DAY9_COLLECTION,
    force_rebuild: bool = False,
) -> dict[str, Any] | None:
    """Create the isolated Day 9 multilingual Qdrant index if missing or forced."""
    from Day8.ingest.vector_store import open_qdrant_client

    client = open_qdrant_client(storage_path)
    try:
        exists = client.collection_exists(collection_name)
        count = int(client.get_collection(collection_name).points_count or 0) if exists else 0
        if exists and count == len(chunks) and not force_rebuild:
            return None
        return build_multilingual_index(
            chunks,
            model_name=model_name,
            storage_path=storage_path,
            collection_name=collection_name,
            client=client,
        )
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Day 9 hybrid search & reranking benchmark.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--multilingual-model", type=str, default=DEFAULT_MULTILINGUAL_MODEL_NAME)
    parser.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args(argv)

    queries = load_mixed_queries(args.queries)
    chunks = load_chunks_from_qdrant(
        storage_path=DAY8_STORAGE_PATH,
        collection_name=DEFAULT_DAY8_COLLECTION,
    )
    print(f"Loaded {len(chunks)} existing Day 8 heading chunks (read-only).")

    index_info = ensure_multilingual_index(
        chunks,
        model_name=args.multilingual_model,
        storage_path=DEFAULT_DAY9_STORAGE_PATH,
        collection_name=DEFAULT_DAY9_COLLECTION,
        force_rebuild=args.rebuild_index,
    )
    if index_info is not None:
        print(
            f"Built Day 9 multilingual index {index_info['collection_name']!r}: "
            f"{index_info['vectors_stored']} vectors ({index_info['embedding_dim']} dims) "
            f"using {index_info['model_name']}."
        )
    else:
        print(f"Reusing existing Day 9 multilingual index {DEFAULT_DAY9_COLLECTION!r}.")

    baseline_dense = DenseRetriever(
        storage_path=DAY8_STORAGE_PATH,
        collection_name=DEFAULT_DAY8_COLLECTION,
        model_name=DAY8_MODEL_NAME,
    )
    multilingual_dense = DenseRetriever(
        storage_path=DEFAULT_DAY9_STORAGE_PATH,
        collection_name=DEFAULT_DAY9_COLLECTION,
        model_name=args.multilingual_model,
    )
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(
        bm25,
        multilingual_dense,
        rrf_k=args.rrf_k,
        candidate_k=args.candidate_k,
    )
    reranker = MultilingualReranker(
        model_name=args.reranker_model,
        device="cpu",
        max_length=512,
        batch_size=8,
        allow_fallback=True,
    )

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    try:
        # Warm-up calls avoid skewing latency with first-run model loading time.
        baseline_dense.search("medical device", top_k=3)
        multilingual_dense.search("medical device", top_k=3)
        reranker.rerank("medical device", chunks[:2], top_k=2)
        reranker_active = reranker.fallback_reason is None

        # A. Baseline dense retrieval (Day 8 existing all-MiniLM-L6-v2)
        rows_a, sum_a = score_method_on_queries(
            "baseline_dense",
            queries,
            lambda q: baseline_dense.search(q, top_k=3),
            eval_k=3,
        )
        all_rows.extend(rows_a)
        summaries.append(sum_a)

        # Diagnostic ablations (BM25-only and Multilingual Dense-only)
        rows_bm25, sum_bm25 = score_method_on_queries(
            "bm25_only",
            queries,
            lambda q: bm25.search(q, top_k=20),
            eval_k=3,
        )
        rows_me5, sum_me5 = score_method_on_queries(
            "multilingual_dense_only",
            queries,
            lambda q: multilingual_dense.search(q, top_k=20),
            eval_k=3,
        )

        # B. Hybrid retrieval (BM25 + multilingual dense + RRF k=60)
        # C. Hybrid + Cross-Encoder Reranking (top 20 -> top 5; evaluate top 3)
        # Cache hybrid top-20 per query so Method C strictly reranks Method B's exact top-20!
        hybrid_cache: dict[str, tuple[list[dict[str, Any]], float]] = {}

        def _run_hybrid(q: str) -> list[dict[str, Any]]:
            t0 = time.perf_counter()
            res = hybrid.search(q, top_k=20)
            elapsed = (time.perf_counter() - t0) * 1000.0
            hybrid_cache[q] = (res, elapsed)
            return res

        rows_b, sum_b = score_method_on_queries(
            "hybrid_rrf",
            queries,
            _run_hybrid,
            eval_k=3,
        )
        all_rows.extend(rows_b)
        summaries.append(sum_b)

        rows_c, sum_c = score_method_on_queries(
            "hybrid_reranked",
            queries,
            lambda q: reranker.rerank(q, hybrid_cache[q][0], top_k=5),
            eval_k=3,
        )
        # Include hybrid latency inside end-to-end reranked latency measurement.
        for row in rows_c:
            rerank_ms = float(row["latency_ms"])
            hyb_ms = hybrid_cache[row["query"]][1]
            row["latency_ms"] = f"{rerank_ms + hyb_ms:.1f}"
        sum_c["avg_latency_ms"] = round(
            sum(float(r["latency_ms"]) for r in rows_c) / len(rows_c), 1
        )
        sum_c["reranker_used"] = reranker_active
        if not reranker_active:
            sum_c["fallback_reason"] = reranker.fallback_reason

        all_rows.extend(rows_c)
        summaries.append(sum_c)

        all_rows.extend(rows_bm25)
        all_rows.extend(rows_me5)
        ablations = [sum_bm25, sum_me5]
    finally:
        baseline_dense.close()
        multilingual_dense.close()

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.results_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 92)
    print("DAY 9 BENCHMARK SUMMARY (10 mixed Tamil/English queries | hit-rate@3)")
    print("=" * 92)
    print(f"{'Method':<26} | {'Hits':>5} | {'Hit-rate@3':>10} | {'Avg ms':>8} | By Language")
    print("-" * 92)
    for s in summaries:
        lang_str = ", ".join(f"{k}:{v}" for k, v in s["by_language"].items())
        print(
            f"{s['method']:<26} | {s['hits']:>2}/{s['total_queries']:<2} | "
            f"{s['hit_rate_at_3']:>9.1f}% | {s['avg_latency_ms']:>8.1f} | {lang_str}"
        )
    print("-" * 92)
    print("Diagnostic ablations (same 10 queries):")
    for s in ablations:
        lang_str = ", ".join(f"{k}:{v}" for k, v in s["by_language"].items())
        print(
            f"{s['method']:<26} | {s['hits']:>2}/{s['total_queries']:<2} | "
            f"{s['hit_rate_at_3']:>9.1f}% | {s['avg_latency_ms']:>8.1f} | {lang_str}"
        )
    print("=" * 92)
    print(f"Reranker active: {reranker_active} ({args.reranker_model})")
    print(f"Saved CSV results to: {args.results_csv}")

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "core_methods": summaries,
            "ablations": ablations,
            "models": {
                "baseline_dense": DAY8_MODEL_NAME,
                "multilingual_dense": args.multilingual_model,
                "reranker": args.reranker_model,
                "reranker_active": reranker_active,
            },
            "rrf_k": args.rrf_k,
            "candidate_k": args.candidate_k,
        }
        with args.summary_out.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"Saved JSON summary to: {args.summary_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
