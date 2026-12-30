# Day 8 – PDF Ingestion Pipeline and Chunking Comparison

**Assignment:** Day 8 — PDF Ingestion Pipeline and Chunking Comparison  
**Project Context:** CareVoice / OpsPilot  
**Tech Stack:** Python 3.12, PyMuPDF (`pymupdf` / `fitz`), `tiktoken` (`cl100k_base`), `sentence-transformers` (`all-MiniLM-L6-v2`), `qdrant-client` (persistent local embedded Qdrant), `pytest`  

## Assignment Objective

Build an end-to-end local PDF ingestion pipeline (`PDF → Parse → Chunk → Embed → Store`) over three real, publicly accessible healthcare/medical-device guidance PDFs, compare **fixed-size chunking (500 tokens, overlap 100)** against **heading-based / semantic chunking**, store both indexes separately in Qdrant (without modifying Day 6's FAQ collection), and evaluate retrieval quality on the exact same **10 evaluation questions** using **hit-rate@3**.

No paid APIs or generative LLM calls are required.

## Project Structure

```text
Day8/
├── data/
│   ├── pdfs/
│   │   ├── mhra_bed_rails_guidance.pdf           # MHRA Bed rails: management and safe use (32 pages)
│   │   ├── mhra_managing_medical_devices.pdf     # MHRA Managing Medical Devices (46 pages)
│   │   └── mhra_medical_device_software_apps.pdf # MHRA Medical device software & apps (43 pages)
│   └── sources.json                              # Original titles, publishers, and source URLs
├── ingest/
│   ├── __init__.py
│   ├── parser.py                                 # PyMuPDF parser (text, headings, tables, metadata)
│   ├── chunkers.py                               # Fixed-size & heading-based chunkers + tiktoken stats
│   ├── embedder.py                               # Reuses Day 6's all-MiniLM-L6-v2 model
│   ├── vector_store.py                           # Isolated Qdrant storage (day8_chunks_fixed / heading)
│   └── main.py                                   # CLI entrypoint (--strategy fixed|heading)
├── evaluation/
│   ├── questions.json                            # 10 grounded evaluation questions
│   ├── evaluate.py                               # Top-3 hit-rate@3 evaluation & CSV writer
│   └── results.csv                               # Actual measured results for both strategies
├── tests/
│   ├── __init__.py
│   ├── test_parser.py                            # Extraction, tables, empty & malformed PDF tests
│   ├── test_chunkers.py                          # Fixed, heading, table-split, stats tests
│   └── test_evaluate.py                          # Matching rules, validation, CSV evaluation tests
├── comparison.md                                 # Full measured comparison & analysis
├── requirements.txt                              # Python dependencies
├── .gitignore                                    # Ignores qdrant_storage/, caches, __pycache__/
└── README.md                                     # This file
```

*(Note: `Day8/qdrant_storage/` is created locally when running the ingestion CLI and is ignored by Git.)*

## Dependencies and Installation

From the repository root (`D:\L&T INTERNSHIP`) using the existing Python 3.12 virtual environment:

```powershell
.\.venv312\Scripts\python.exe -m pip install -r Day8\requirements.txt
```

Core dependencies:
- `pymupdf>=1.24.0` (PDF text, font metadata, TOC bookmarks, and table extraction)
- `sentence-transformers>=3.0.0` (local `sentence-transformers/all-MiniLM-L6-v2` embeddings, reused from Day 6)
- `qdrant-client>=1.12.0` (persistent local embedded vector database, reused from Day 6)
- `tiktoken>=0.7.0` (`cl100k_base` token counting for both strategies)
- `pytest>=8.0.0` (automated unit tests)

*(First-time runs require network access once to cache `all-MiniLM-L6-v2` and `tiktoken`'s `cl100k_base` encoding locally; subsequent runs work completely offline.)*

## How PDF Parsing Works

Implemented in [ingest/parser.py](ingest/parser.py) using PyMuPDF:
1. Opens each PDF safely, raising clear errors for missing or corrupted files and skipping blank pages without shifting original 1-indexed page numbers.
2. Estimates each document's dominant body font size (excluding `< 9 pt` diagram/footnote fonts when standard body text accounts for >= 40% of characters).
3. Strips repetitive running headers/footers (e.g., `Page X of Y`, copyright notices, and repeated navigation labels).
4. Extracts tables via `page.find_tables()`:
   - Well-structured tables (>= 2 rows, >= 2 columns, >= 35% populated cells after removing empty rows/columns) are formatted as Markdown (`content_type="table"`).
   - Poorly structured tables or extraction failures fall back to readable clipped raw text (`content_type="table_raw"`) instead of being silently dropped.
   - Text blocks overlapping extracted table bounding boxes are skipped to avoid duplicate content.
5. Detects headings using font size, bold styling, numbered heading patterns, and embedded PDF TOC bookmarks.
6. Preserves required metadata on every extracted record: `source`, `source_url`, `page_number`, `section_heading`, `content_type`, and `extracted_text`.

## Chunking Strategies

Implemented in [ingest/chunkers.py](ingest/chunkers.py). Both strategies use **`tiktoken` (`cl100k_base`)** for consistent token counting.

### Strategy A — Fixed-size Chunking (`fixed`)
- Builds a continuous token stream per PDF so content across page boundaries is never truncated or dropped.
- Target size: **500 tokens**, overlap: **100 tokens** (both configurable via `--chunk-size` and `--overlap`).
- Tracks token spans back to exact `page_number` / `page_numbers`, dominant `section_heading`, and `content_type`.

### Strategy B — Heading-based / Semantic Chunking (`heading`)
- Groups consecutive paragraphs under the same detected `section_heading`.
- Prepends `Section: <heading>` context to each chunk.
- Keeps tables intact unless a single table exceeds `max_tokens` (default: **600 tokens**), in which case it splits by table rows and repeats the header row in each continuation chunk.
- Splits oversized prose paragraphs on sentence boundaries before falling back to token splits.

## How to Run Each Strategy

Run from the repository root (`D:\L&T INTERNSHIP`):

```powershell
# Strategy A: Fixed-size chunking (500 tokens, overlap 100) -> collection: day8_chunks_fixed
.\.venv312\Scripts\python.exe -m Day8.ingest.main --strategy fixed

# Strategy B: Heading-based chunking (max 600 tokens) -> collection: day8_chunks_heading
.\.venv312\Scripts\python.exe -m Day8.ingest.main --strategy heading
```

Optional flags: `--chunk-size`, `--overlap`, `--max-tokens`, `--pdf-dir`, `--sources`, `--storage-path`, `--collection`, `--model`, `--stats-out`.

## How to Run Evaluation

After ingesting both strategies:

```powershell
.\.venv312\Scripts\python.exe -m Day8.evaluation.evaluate
```

This runs the 10 shared questions in [evaluation/questions.json](evaluation/questions.json) against both Qdrant collections (`day8_chunks_fixed` and `day8_chunks_heading`), prints per-question HIT/MISS results and chunk statistics, and saves detailed results to [evaluation/results.csv](evaluation/results.csv).

## How to Run Tests

```powershell
.\.venv312\Scripts\python.exe -m pytest Day8\tests -v
```

## Viewing Comparison Results

- Summary table, per-question analysis, extraction issues, and recommendations: [comparison.md](comparison.md)
- Machine-readable evaluation output: [evaluation/results.csv](evaluation/results.csv)

## Known Limitations

- `sentence-transformers/all-MiniLM-L6-v2` truncates inputs past ~256 tokens, which affects fixed-size 500-token chunks more heavily than shorter heading-based chunks.
- Heading-based chunking currently emits some very short chunks (39 chunks under 15 tokens, minimum 1 token) from stray diagram/table labels in complex PDFs.
- Decision-tree flowcharts in `mhra_medical_device_software_apps.pdf` lose arrow/branch structure during plain-text extraction.
- The evaluation benchmark has 10 questions; larger test sets and hybrid BM25 + vector retrieval would provide stronger statistical confidence.
