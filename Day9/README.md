# Day 9 – Hybrid Search with BM25, RRF, and Cross-Encoder Reranking

**Assignment:** Hybrid Search using BM25 + Dense Retrieval + Reciprocal Rank Fusion + Cross-Encoder Reranking  
**Project Context:** CareVoice / OpsPilot  
**Tech Stack:** Python 3.12, `rank-bm25` (`BM25Okapi`), `sentence-transformers` (`intfloat/multilingual-e5-small`, `Alibaba-NLP/gte-multilingual-reranker-base`, plus Day 8 baseline `all-MiniLM-L6-v2`), `qdrant-client`, `pytest`  

## Hybrid Search Architecture

```text
User Query (English / Tamil / Tamil-English mixed)
   │
   ├──► BM25Okapi (Day 8 chunks, Unicode/Tamil + code tokenizer) ──► Top 20 ──┐
   │                                                                          ├──► RRF Fusion (k=60, dedup by chunk_id) ──► Top 20
   └──► Qdrant Dense Search (multilingual-e5-small, COSINE)      ──► Top 20 ──┘
                                                                                       │
                                                                                       ▼
                                            Cross-Encoder Reranker (gte-multilingual-reranker-base)
                                                                                       │
                                                                                       ▼
                                                                             Final Top 5 (eval @3)
```

Optional `MetadataFilter` (`source`, `page_number`, `section`, `content_type`) works consistently across both BM25 and Qdrant dense retrieval.

## Project Structure

```text
Day9/
├── retrieval/
│   ├── __init__.py
│   ├── chunk_loader.py       # Read-only loader for Day 8 chunks + shared MetadataFilter
│   ├── bm25_retriever.py     # BM25Okapi keyword search + Tamil/code-aware tokenizer
│   ├── dense_retriever.py    # Configurable Qdrant dense search (MiniLM & multilingual-e5-small)
│   ├── hybrid_retriever.py   # BM25 + Dense + Reciprocal Rank Fusion (k=60)
│   └── reranker.py           # Multilingual CrossEncoder reranker (top 20 -> top 5) + fallback
├── evaluation/
│   ├── baseline_day8.json    # Preserved Day 8 baseline metrics
│   ├── mixed_queries.json    # 10 mixed Tamil/English queries grounded in Day 8 chunks
│   ├── evaluate.py           # 3-way benchmark + diagnostic ablations -> results.csv
│   └── results.csv           # Actual measured per-query results
├── tests/
│   ├── __init__.py
│   ├── test_bm25.py          # Tokenization, Tamil/code lookup, filters, validation
│   ├── test_hybrid.py        # RRF math, deduplication, in-memory Qdrant hybrid search
│   ├── test_reranker.py      # Top-5 reranking, metadata preservation, fallback behavior
│   └── test_evaluate.py      # Query integrity, relevance matching, metric calculation
├── benchmark.md              # Full benchmark table, model audit, per-query analysis
├── requirements.txt          # Python dependencies
├── .gitignore                # Ignores qdrant_storage/, caches, __pycache__/
└── README.md                 # This file
```

*(Note: `Day9/qdrant_storage/` holds the isolated `day9_chunks_heading_me5` multilingual Qdrant collection and is ignored by Git. Day 8's `Day8/qdrant_storage/` is accessed read-only and never modified.)*

## Model Selection (Tamil + English Verification)

- **Baseline dense (preserved from Day 8):** `sentence-transformers/all-MiniLM-L6-v2` (384 dims) — English-only WordPiece (`[UNK]` on Tamil words); kept configurable so Day 8 experiments remain reproducible.
- **Multilingual dense (Day 9):** `intfloat/multilingual-e5-small` (384 dims, XLM-RoBERTa-base) — documented support for 100+ languages including Tamil (`ta`) and English (`en`); automatically applies `"query: "` and `"passage: "` prefixes.
- **Multilingual cross-encoder (Day 9):** `Alibaba-NLP/gte-multilingual-reranker-base` (~306M params) — documented support for 70+ languages explicitly tagged `ta`, chosen over `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (which excludes Tamil). Runs in `torch.float32` on CPU with an explicit fallback if offline weights are missing.

## Installation

From the repository root (`D:\L&T INTERNSHIP`):

```powershell
.\.venv312\Scripts\python.exe -m pip install -r Day9\requirements.txt
```

## Running the Benchmark & Evaluation

```powershell
.\.venv312\Scripts\python.exe -m Day9.evaluation.evaluate
```

On the first run, the script:
1. Reads all 265 chunks from `Day8/qdrant_storage/day8_chunks_heading` (read-only).
2. Builds the isolated multilingual Qdrant collection `Day9/qdrant_storage/day9_chunks_heading_me5` using `intfloat/multilingual-e5-small` (pass `--rebuild-index` to recreate).
3. Evaluates all 10 queries in [evaluation/mixed_queries.json](evaluation/mixed_queries.json) across `baseline_dense`, `hybrid_rrf`, `hybrid_reranked` (plus `bm25_only` and `multilingual_dense_only` ablations).
4. Saves detailed results to [evaluation/results.csv](evaluation/results.csv).

Optional flags: `--queries`, `--results-csv`, `--summary-out`, `--multilingual-model`, `--reranker-model`, `--rrf-k`, `--candidate-k`, `--rebuild-index`.

## Using Metadata Filters (Python)

```python
from Day9.retrieval.chunk_loader import MetadataFilter, load_chunks_from_qdrant
from Day9.retrieval.bm25_retriever import BM25Retriever
from Day9.retrieval.dense_retriever import DenseRetriever, DEFAULT_DAY9_COLLECTION, DEFAULT_DAY9_STORAGE_PATH, DEFAULT_MULTILINGUAL_MODEL_NAME
from Day9.retrieval.hybrid_retriever import HybridRetriever

chunks = load_chunks_from_qdrant()
bm25 = BM25Retriever(chunks)
dense = DenseRetriever(
    storage_path=DEFAULT_DAY9_STORAGE_PATH,
    collection_name=DEFAULT_DAY9_COLLECTION,
    model_name=DEFAULT_MULTILINGUAL_MODEL_NAME,
)
hybrid = HybridRetriever(bm25, dense)

flt = MetadataFilter(source="mhra_bed_rails_guidance.pdf", page_number=25, content_type="mixed")
hits = hybrid.search("BS EN 60601-2-52 mattress height", top_k=5, metadata_filter=flt)
dense.close()
```

## Running Tests

```powershell
.\.venv312\Scripts\python.exe -m pytest Day9\tests -v
```

## Known Limitations

- Cross-encoder reranking averages ~6.93 s/query on CPU (`20` pairs, `float32`); GPU acceleration, quantization, or smaller `candidate_k` would be needed for low-latency interactive chat.
- `BM25Okapi` returns `0.0` scores on pure Tamil queries against English PDFs and still supplies arbitrary-order candidates to RRF (causing minor tie noise before reranking).
- Tamil evaluation queries were not reviewed by a native Tamil speaker; review before production use.
- See [benchmark.md](benchmark.md) for full measured results and ablation details.
