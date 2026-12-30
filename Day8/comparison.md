# Day 8 Chunking Strategy Comparison

**Project:** CareVoice / OpsPilot  
**Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, local CPU, L2-normalized cosine similarity)  
**Vector Database:** Qdrant (persistent local embedded storage at `Day8/qdrant_storage/`, isolated from Day 6)  
**Token-Counting Method:** `tiktoken` (`cl100k_base` encoding), applied identically to both strategies and all statistics  
**Evaluation Set:** 10 identical questions ([questions.json](evaluation/questions.json)) grounded in the three real MHRA PDFs  

## Summary Comparison Table

| Strategy | Total chunks | Average chunk size | Hit-rate@3 |
| --- | ---: | ---: | ---: |
| Fixed-size (500, overlap 100) | 127 | 495.00 tokens | 90.0% (9/10) |
| Heading-based / semantic | 265 | 188.83 tokens | 100.0% (10/10) |

### Full Chunk Statistics

| Metric | Fixed-size (500, overlap 100) | Heading-based / semantic (`max_tokens=600`) |
| --- | ---: | ---: |
| Total chunks | 127 | 265 |
| Average chunk size (tokens) | 495.00 | 188.83 |
| Minimum chunk size (tokens) | 109 | 1 |
| Maximum chunk size (tokens) | 500 | 588 |
| Rank-1 hits | 8/10 | 9/10 |
| Rank-2 hits | 1/10 | 1/10 |
| Misses (not in top 3) | 1/10 | 0/10 |
| Hit-rate@3 | **90.0%** | **100.0%** |
| Qdrant collection | `day8_chunks_fixed` | `day8_chunks_heading` |

*Token counting:* Every chunk size above is measured using `tiktoken.get_encoding("cl100k_base")`.

## Source Documents Used

1. **`mhra_bed_rails_guidance.pdf`** — *Bed rails: management and safe use* (32 pages, 395 records, 57 headings, 5 Markdown tables)
   - Source URL: https://assets.publishing.service.gov.uk/media/64ede752da84510014632343/Bed_rails_guidance.pdf
2. **`mhra_managing_medical_devices.pdf`** — *Managing Medical Devices: Guidance for health and social care organisations* (46 pages, 581 records, 119 headings, 2 Markdown tables)
   - Source URL: https://assets.publishing.service.gov.uk/media/6089dc938fa8f51b91f3d82f/Managing_medical_devices.pdf
3. **`mhra_medical_device_software_apps.pdf`** — *Medical device stand-alone software including apps (including IVDMDs)* (43 pages, 650 records, 73 headings, 2 Markdown tables)
   - Source URL: https://assets.publishing.service.gov.uk/media/6abf6c8c943e890cb55e5e52/Medical_device_stand-alone_software_including_apps__including_IVDMDs.pdf

## 1. How Fixed-Size Chunking Works

Fixed-size chunking (`chunk_fixed_size` in [chunkers.py](ingest/chunkers.py)) converts each PDF's ordered extracted records into a single continuous `cl100k_base` token stream so content across page boundaries is never dropped. It then slides a fixed **500-token** window forward by a stride of **400 tokens** (`chunk_size - overlap = 500 - 100`), producing intentional **100-token** overlap between consecutive chunks.

For every chunk, token spans map back to the original document metadata:
- `source` and `source_url` identify the PDF.
- `page_number` records the starting page and `page_numbers` lists every page spanned by the window.
- `section_heading` uses the dominant (highest token-overlap) heading in that window.
- `content_type` tracks whether the chunk contains `text`, `table`, or `mixed` content.

## 2. How Heading-Based Chunking Works

Heading-based chunking (`chunk_by_heading` in [chunkers.py](ingest/chunkers.py)) respects the logical structure of each document instead of slicing blindly by token count:
- It groups consecutive paragraphs under the same detected `section_heading` into coherent sections.
- It prepends `Section: <heading>` to each chunk so the embedding explicitly encodes section context.
- It keeps extracted tables intact as single blocks whenever they fit within `max_tokens=600`. When a single Markdown table exceeds `max_tokens`, it splits by **row boundaries** and repeats the table header row in every continuation chunk.
- When a prose paragraph exceeds `max_tokens`, it splits on **sentence boundaries** first (falling back to token splits only for a single sentence longer than `max_tokens`).
- Page numbers, source filenames, source URLs, section headings, and content types are preserved on every chunk.

## 3. Actual Evaluation Results

Both collections were queried with the exact same 10 questions ([questions.json](evaluation/questions.json)) using top-3 cosine similarity search. A question counts as a **HIT** if at least one of the top 3 retrieved chunks matches the expected source PDF **and** either the expected page (including `page_numbers` for multi-page chunks) or the expected section heading. Full per-question outputs are saved in [results.csv](evaluation/results.csv).

| ID | PDF | Page | Expected Section | Fixed-size (rank / top score) | Heading-based (rank / top score) |
| --- | --- | ---: | --- | --- | --- |
| Q01 | `mhra_bed_rails_guidance.pdf` | 14 | What to avoid | HIT (rank 1, 0.7900) | HIT (rank 2, 0.7302) |
| Q02 | `mhra_bed_rails_guidance.pdf` | 25 | Appendix 2 | HIT (rank 1, 0.5904) | HIT (rank 1, 0.6700) |
| Q03 | `mhra_bed_rails_guidance.pdf` | 19 | Maintenance | HIT (rank 1, 0.7622) | HIT (rank 1, 0.7771) |
| Q04 | `mhra_managing_medical_devices.pdf` | 7 | Records | HIT (rank 1, 0.8134) | HIT (rank 1, 0.8064) |
| Q05 | `mhra_managing_medical_devices.pdf` | 9 | Monitoring and audit | HIT (rank 1, 0.6746) | HIT (rank 1, 0.7393) |
| Q06 | `mhra_managing_medical_devices.pdf` | 26 | 8.1.1 Audit and review | HIT (rank 2, 0.5308) | HIT (rank 1, 0.6805) |
| Q07 | `mhra_managing_medical_devices.pdf` | 36 | Decommissioning | HIT (rank 1, 0.7374) | HIT (rank 1, 0.7130) |
| Q08 | `mhra_medical_device_software_apps.pdf` | 12 | Decision support | HIT (rank 1, 0.7767) | HIT (rank 1, 0.8136) |
| Q09 | `mhra_medical_device_software_apps.pdf` | 40 | Appendix 2 – Clinical calculators | **MISS** (top 0.6390, p.1–2) | **HIT (rank 1, 0.7375)** |
| Q10 | `mhra_medical_device_software_apps.pdf` | 42 | Field Safety Notices (FSN) | HIT (rank 1, 0.4870) | HIT (rank 1, 0.7722) |

## 4. Which Strategy Performed Better?

On this 10-question benchmark, **heading-based chunking outperformed fixed-size chunking**:
- **Higher hit-rate@3:** 100.0% (10/10) vs. 90.0% (9/10).
- **Stronger rank-1 accuracy:** 9/10 vs. 8/10.
- **Sharper semantic similarity on focused sections:** notably Q09 (missed by fixed-size, hit rank 1 at `0.7375` by heading-based), Q10 (`0.7722` vs. `0.4870`, `+0.2852`), and Q06 (`0.6805` vs. `0.5308`, `+0.1497`).
- **One notable trade-off (Q01):** fixed-size placed `What to avoid` (p.14) at rank 1 (`0.7900`), while heading-based placed it at rank 2 (`0.7302`) behind the directly adjacent `Case study 3 – User entrapment in inappropriate gaps` (p.13, `0.7941`). Because fixed-size spanned p.13–14 together, both topics lived inside a single chunk.

With only 10 evaluation questions, a 1-question gap (10/10 vs. 9/10) should be interpreted as promising directional evidence rather than a statistically conclusive proof across all healthcare PDFs.

## 5. How Chunk Size Affects Retrieval

- **Embedding model truncation limit:** `sentence-transformers/all-MiniLM-L6-v2` truncates inputs beyond ~256 WordPiece tokens. Fixed-size chunks averaged **495.00 tokens**, meaning roughly the second half of nearly every fixed-size chunk is silently truncated when MiniLM generates its vector! That directly hurts retrieval whenever the key answer lives near the end of a 500-token chunk (as seen with Q09).
- **Topic dilution:** Larger fixed-size chunks blend multiple headings and unrelated pages into a single averaged vector. For Q06, fixed-size returned `p.25,26` under `Management policy for medical devices` at rank 2 (`0.5308`), whereas heading-based isolated `8.1.1 Audit and review` on `p.26` alone at rank 1 (`0.6805`).
- **Index size and granularity:** Heading-based chunking produced **2.09× more chunks** (265 vs. 127), increasing storage and embedding time slightly in exchange for cleaner, more focused vectors.

## 6. Why Page Number and Source Metadata Matter for Citations

In a clinical operations assistant like CareVoice / OpsPilot, an answer without a verifiable citation is unusable for audits or safety compliance:
- **`source` and `source_url`** let engineers and auditors trace every retrieved statement back to the exact official MHRA publication and verify whether a newer revision exists.
- **`page_number` / `page_numbers`** allow UIs to jump straight to the exact PDF page (notice heading-based chunks often pinpoint a single page like `p.40` or `p.42`, whereas fixed-size chunks frequently span 2–3 pages like `p.41,42,43`).
- **`section_heading`** provides human-readable context inside citations (e.g., *Managing Medical Devices, p. 26 — 8.1.1 Audit and review*).

## 7. Problems Encountered During PDF and Table Extraction

1. **Visio-exported flowchart PDF (`mhra_medical_device_software_apps.pdf`):** This PDF contains dense 8 pt flowchart labels and repeated navigation bars (`Device decision flow chart`, `Medical purpose flow chart`, `Index`, `Back`). In our initial parser run, the naive character-count font mode selected **8.0 pt** (30,642 chars) over **12.0 pt** (29,401 chars), misclassifying **874 lines as headings** and generating **1,068 degenerate heading chunks (avg 46.4 tokens)**. Filtering out `< 9 pt` annotation fonts during body-font estimation reduced false headings from 874 to **73 clean headings**.
2. **Bare section numbers (`mhra_managing_medical_devices.pdf`):** Sub-section numbers like `1.1`, `2.3`, and `2.5` appeared on separate lines from their bold titles (`Aims of the guidance`, `Device management policy`). Adding a bare-number rejection rule kept those numbers out of `section_heading`.
3. **Merged/empty cells in bordered safety tables (`mhra_bed_rails_guidance.pdf` p.25–30):** PyMuPDF's `find_tables()` detected all 9 tables across the three PDFs as Markdown tables (`tables_markdown=5+2+2`), but merged cells produced several blank columns and split multi-line header rows. Stripping fully empty rows/columns before Markdown conversion kept the extracted dimension tables readable and searchable (proven by Q02 hitting rank 1 for both strategies).
4. **Short orphan/label chunks in heading-based mode:** Even after filtering headings, **39 heading chunks were shorter than 15 tokens** (e.g., stray table-header/diagram labels such as `Description`, `Diagram`, `Reference`, `Guidance`, `Appendix` on p.28 of the bed rails PDF), pulling `min_tokens` down to `1`.

## 8. Limitations and Possible Improvements

- **Merge tiny chunks (`< 30` tokens):** Merging short heading-only or label chunks into adjacent content blocks within the same document would eliminate the 39 ultra-short chunks in `heading` mode and reduce noise in the vector store.
- **Align chunk size with embedding model limits:** Because `all-MiniLM-L6-v2` truncates past 256 tokens, testing smaller fixed chunks (e.g., 200 tokens, overlap 50) or switching to a longer-context embedding model (512+ tokens, such as `BAAI/bge-base-en-v1.5` or `nomic-embed-text`) would give a fairer comparison against heading-based chunking.
- **Hybrid retrieval + reranking:** Combining dense vector search with BM25 keyword search (helpful for exact regulatory codes like `BS EN 60601-2-52:2010` or `UKCA`) and a cross-encoder reranker would further strengthen precision.
- **Larger evaluation benchmark:** Expanding from 10 to 30–50 questions (including multi-table lookups and cross-page questions) and tracking MRR@3 or nDCG@3 in addition to hit-rate@3 would give stronger statistical confidence.
- **Visual/flowchart understanding:** `mhra_medical_device_software_apps.pdf` contains decision flowcharts whose arrows and branches are lost in plain text extraction; layout-aware or vision-LLM extraction could preserve decision paths.
