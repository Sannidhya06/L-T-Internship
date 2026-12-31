# Day 9 Benchmark: Hybrid Search (BM25 + Dense + RRF) and Cross-Encoder Reranking

**Project:** CareVoice / OpsPilot  
**Corpus:** 265 heading-based chunks loaded read-only from Day 8 (`Day8/qdrant_storage/day8_chunks_heading`) covering three official UK MHRA guidance PDFs  
**Evaluation Set:** 10 mixed Tamil/English queries ([mixed_queries.json](evaluation/mixed_queries.json)) — 3 English, 4 Tamil–English code-mixed, 3 pure Tamil  
**Raw Results:** [results.csv](evaluation/results.csv)  

## Main Benchmark Table

| Retrieval method | Hits | Hit-rate@3 | Avg latency | Notes |
| --- | ---: | ---: | ---: | --- |
| Baseline dense | 6/10 | 60.0% | 11.7 ms | Existing Day 8 `sentence-transformers/all-MiniLM-L6-v2` (English-only) |
| BM25 + Dense + RRF | 8/10 | 80.0% | 17.8 ms | `BM25Okapi` + `intfloat/multilingual-e5-small`, RRF `k=60`, top-20 fused |
| Hybrid + Cross-Encoder | **10/10** | **100.0%** | 6,929.7 ms | `Alibaba-NLP/gte-multilingual-reranker-base` reranking top-20 → top-5 (evaluated at top-3) |

### Diagnostic Ablations & Language Breakdown (Same 10 Queries)

| Method | Hits | Hit-rate@3 | Avg ms | English (3) | Mixed (4) | Tamil (3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_dense` (`all-MiniLM-L6-v2`) | 6/10 | 60.0% | 11.7 | 2/3 | 4/4 | **0/3** |
| `bm25_only` (`BM25Okapi`) | 7/10 | 70.0% | 0.9 | 3/3 | 4/4 | **0/3** |
| `multilingual_dense_only` (`multilingual-e5-small`) | 8/10 | 80.0% | 19.6 | 3/3 | 4/4 | 1/3 |
| `hybrid_rrf` (BM25 + `multilingual-e5-small`, `k=60`) | 8/10 | 80.0% | 17.8 | 3/3 | 4/4 | 1/3 |
| `hybrid_reranked` (`gte-multilingual-reranker-base`) | **10/10** | **100.0%** | 6,929.7 | **3/3** | **4/4** | **3/3** |

*Every HIT recorded across all methods above matched the exact ground-truth `chunk_id` (`exact_chunk_id`).*

### Preserved Day 8 Baseline (Reference)

Saved in [baseline_day8.json](evaluation/baseline_day8.json). Day 8 evaluated **10 English-only questions** (`Day8/evaluation/questions.json`) over the same three MHRA PDFs using `sentence-transformers/all-MiniLM-L6-v2`:
- Fixed-size (500 tokens, overlap 100): `127` chunks, avg `495.00` tokens, **9/10 (90.0%)** hit-rate@3
- Heading-based (`max_tokens=600`): `265` chunks, avg `188.83` tokens, **10/10 (100.0%)** hit-rate@3

Day 9 uses a distinct **10-query mixed Tamil/English benchmark** over those same 265 Day 8 heading-based chunks, so the 60% → 80% → 100% comparison is strictly apples-to-apples on identical queries and relevance criteria.

## 1. BM25 Keyword Retrieval

Implemented in [bm25_retriever.py](retrieval/bm25_retriever.py) using `rank-bm25` (`BM25Okapi`):
- Uses a Unicode-aware tokenizer preserving complete Tamil script words (`U+0B80..U+0BFF`, including combining vowel/virama marks that Python's `\w+` drops) alongside English words and technical codes (`60601-2-52:2010`, `MEDDEV`, `2.1/6`, `10.2.1`, `8.1.1`).
- Also indexes alphanumeric subparts of hyphenated/dotted/slashed codes so partial queries still match.
- Returns the top 20 candidates with full metadata and BM25 rank/score.
- **Measured strength:** `3/3` English and `4/4` code-mixed queries at **0.9 ms** average latency (e.g., MQ01 `60 mm` / `120 mm` entrapment gaps, missed by Day 8's English dense baseline, hit rank 1 with BM25).
- **Measured limitation:** `0/3` pure Tamil queries (all zero scores because the indexed MHRA PDFs are written in English).

## 2. Dense Retrieval

Implemented in [dense_retriever.py](retrieval/dense_retriever.py), reusing Day 8's embedded Qdrant engine (`Distance.COSINE`) without mutating Day 8 storage:
- Keeps Day 8's `sentence-transformers/all-MiniLM-L6-v2` selectable and reproducible against `Day8/qdrant_storage/day8_chunks_heading`.
- Adds configurable multilingual index `Day9/qdrant_storage/day9_chunks_heading_me5` using `intfloat/multilingual-e5-small` (384 dimensions) with required `"query: "` and `"passage: "` prefixes.
- Supports shared `MetadataFilter` constraints (`source`, `page_number`, `section`, `content_type`).

## 3. Reciprocal Rank Fusion (RRF)

Implemented in [hybrid_retriever.py](retrieval/hybrid_retriever.py):
- Retrieves top 20 from `BM25Okapi` and top 20 from dense vector search.
- Fuses rankings strictly by position—never adding raw BM25 scores and cosine similarities:
  $$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{dense}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
- Deduplicates strictly by `chunk_id`, preserves all metadata plus `bm25_rank`, `bm25_score`, `dense_rank`, `dense_score`, `rrf_rank`, and `rrf_score`, and returns the top 20 fused candidates.

## 4. Cross-Encoder Reranking

Implemented in [reranker.py](retrieval/reranker.py) using `sentence-transformers` `CrossEncoder`:
- Model: **`Alibaba-NLP/gte-multilingual-reranker-base`** (~306M parameters, encoder-only, `max_length=512`, `torch.float32` on CPU).
- Takes the top 20 fused candidates from hybrid retrieval, scores every `[query, chunk_text]` pair with joint cross-attention, sorts by relevance score descending, and returns the top 5 results (evaluated at top-3 for fair comparison).
- Includes an explicit, warning-logged fallback preserving RRF order (`reranker_used=False`) if the model cannot be loaded. During the benchmark below, **`reranker_used=True`** on all 10 queries.

## 5. Model Details and Multilingual (Tamil/English) Support

| Role | Model | Documented Tamil Support | Local Verification |
| --- | --- | --- | --- |
| Baseline dense (Day 8) | `sentence-transformers/all-MiniLM-L6-v2` | **No** (English-only WordPiece) | Emits `[UNK]` on Tamil (`உபகரண`), splits Tamil into char subwords; **0/3** on pure Tamil queries (scores `0.15–0.19`). |
| Multilingual dense (Day 9) | `intfloat/multilingual-e5-small` | **Yes** (100+ languages incl. `ta`, XLM-RoBERTa-base) | Cross-lingual cosine `0.935` on Tamil query vs. English maintenance sentence; **8/10** standalone hit-rate@3. |
| Rejected reranker candidate | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | **No** (14 mMARCO languages; excludes Tamil) | Deliberately **not** used after checking documented language list. |
| Multilingual reranker (Day 9) | `Alibaba-NLP/gte-multilingual-reranker-base` | **Yes** (70+ languages explicitly tagged `ta`) | Scored Tamil query vs. English relevant text **`0.9007`** vs. irrelevant **`0.0366`**; promoted all 3/3 Tamil queries to rank 1. |

## 6. Tamil/English Query Evaluation Notes

- The 10 queries in [mixed_queries.json](evaluation/mixed_queries.json) cover 3 English, 4 Tamil–English code-mixed (including exact standards `BS EN 60601-2-52:2010`, `8.1.1`, `10.2.1`, `BS ISO/IEC 15408`, `IS5`, `MEDDEV 2.12/1 rev.8`), and 3 pure Tamil queries.
- **Transparency note:** No native Tamil-speaking reviewer was available during this automated run. The Tamil phrasing was drafted programmatically and should be reviewed by a native Tamil speaker for natural clinical phrasing before production use.

## 7. Per-Query Before / After Comparison

| ID | Lang | Expected Source / Page / Section | Baseline Dense (rank / score) | Hybrid RRF (rank / score) | Hybrid + Reranker (rank / score) |
| --- | --- | --- | --- | --- | --- |
| MQ01 | English | `mhra_bed_rails_guidance.pdf` p.14 (`What to avoid`) | **MISS** (top p.25–26, 0.7081) | HIT rank 1 (0.0328) | HIT rank 1 (0.8870) |
| MQ02 | mixed | `mhra_bed_rails_guidance.pdf` p.25 (`Appendix 2`) | HIT rank 1 (0.6498) | HIT rank 1 (0.0328) | HIT rank 1 (0.8016) |
| MQ03 | Tamil | `mhra_bed_rails_guidance.pdf` p.18 (`Maintenance`) | **MISS** (noise, 0.1879) | **MISS** (top p.5, 0.0292) | **HIT rank 1 (0.9646)** |
| MQ04 | Tamil | `mhra_managing_medical_devices.pdf` p.7 (`Records`) | **MISS** (noise, 0.1822) | **MISS** (top p.8, 0.0284) | **HIT rank 1 (0.7123)** |
| MQ05 | English | `mhra_managing_medical_devices.pdf` p.9 (`Reporting adverse incidents`) | HIT rank 1 (0.7384) | HIT rank 1 (0.0328) | HIT rank 1 (0.9167) |
| MQ06 | mixed | `mhra_managing_medical_devices.pdf` p.26 (`8.1.1 Audit and review`) | HIT rank 1 (0.5922) | HIT rank 1 (0.0328) | HIT rank 1 (0.6959) |
| MQ07 | mixed | `mhra_managing_medical_devices.pdf` p.36 (`10.2.1 Erasing stored data`) | HIT rank 1 (0.8113) | HIT rank 1 (0.0328) | HIT rank 1 (0.7863) |
| MQ08 | Tamil | `mhra_medical_device_software_apps.pdf` p.12 (`Monitors fitness/health/wellbeing`) | **MISS** (noise, 0.1623) | HIT rank 2 (0.0164) | **HIT rank 1 (0.7252)** |
| MQ09 | English | `mhra_medical_device_software_apps.pdf` p.40 (`Appendix 2 – Clinical calculators`) | HIT rank 1 (0.7253) | HIT rank 1 (0.0325) | HIT rank 1 (0.9082) |
| MQ10 | mixed | `mhra_medical_device_software_apps.pdf` p.42 (`Field Safety Notices (FSN)`) | HIT rank 1 (0.4187) | HIT rank 1 (0.0328) | HIT rank 1 (0.6160) |

## 8. Key Findings from Measured Results

1. **Multilingual embeddings + BM25 RRF raised hit-rate@3 from 60% → 80% (+20 pp)** while adding only **~6 ms** average latency (`11.7 ms` → `17.8 ms`).
2. **BM25 rescued exact technical/numeric queries:** MQ01 (`60 mm` and `120 mm` entrapment gaps) failed with `all-MiniLM-L6-v2` (ranked the Appendix 2 table above `What to avoid`), while `bm25_only` and `hybrid_rrf` both placed it at rank 1. On MQ09 (`MEDDEV 2.1/6`), BM25 lifted `multilingual-e5-small`'s rank-2 hit to rank 1 via RRF.
3. **Cross-encoder reranking closed the Tamil cross-lingual gap to 10/10 (100.0%):** For MQ03 and MQ04, `hybrid_rrf` had the right English chunk inside its top-20 pool but missed top-3; `gte-multilingual-reranker-base` promoted both straight to **rank 1** (`0.9646` on MQ03, `0.7123` on MQ04). On MQ08 it moved the target from rank 2 to rank 1.
4. **Real CPU latency trade-off:** Cross-encoder reranking of 20 pairs on an 8-thread CPU averaged **6.93 s per query** (vs. **17.8 ms** for hybrid RRF — ~390× slower).

## 9. Limitations and Next Improvements

- **Zero-score BM25 noise in RRF:** On pure Tamil queries against English PDFs (MQ03, MQ04, MQ08), `BM25Okapi` returns `0.0000` for every chunk yet still supplies arbitrary rank-ordered top-20 IDs. On MQ08, an irrelevant `0.0000`-score BM25 tie-breaker (`heading::mhra_bed_rails_guidance.pdf::0`) pushed the true multilingual dense rank-1 match down to RRF rank 2! Filtering out `bm25_score <= 0` candidates before RRF would fix that cleanly.
- **CPU reranking latency:** 6.93 s/query is acceptable for offline evaluation or async workflows, but too slow for synchronous chat UX without GPU acceleration, INT8/ONNX quantization, or shrinking `candidate_k` from 20 to 10.
- **Small query set (10 queries) & Tamil review:** Expanding to 30–50 native-Tamil-verified queries (including Tanglish/romanized Tamil and harder distractors) and tracking MRR@3 / nDCG@3 would strengthen statistical confidence.
- **No translation/indexing of documents:** All source PDFs are English; adding Tamil metadata glossaries or bilingual summaries could improve lexical BM25 recall on pure Tamil queries.
