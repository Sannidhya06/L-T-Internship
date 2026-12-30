# Day 6 – Embeddings and Semantic Vector Search

**Assignment:** Day 6 – Embeddings and Vector Search  
**Domain:** Hospital Equipment Support & Maintenance FAQs  
**Tech Stack:** Python 3.12, `sentence-transformers` (`all-MiniLM-L6-v2`), `qdrant-client` (persistent local Qdrant), `pytest`  
**Note:** No generative LLM API calls are used in this assignment—answers are retrieved directly from the FAQ dataset using embeddings and vector similarity.

## Objective
Build a semantic FAQ search system over **50 synthetic hospital equipment FAQs** that matches user questions by *meaning* instead of exact keywords, store embeddings in a real vector database (**Qdrant**), retrieve the top 3 matches for natural-language queries, and evaluate retrieval quality on **10 predefined paraphrased queries** using **hit-rate@3**.

## Key Concepts

### What Are Embeddings?
An embedding converts text into a fixed-length list of numbers (a vector) that captures semantic meaning. Texts with similar meaning produce vectors that point in similar directions in vector space.

### Keyword Search vs. Semantic Search
- **Keyword search** looks for exact word overlap. Searching *"routine servicing for MRI scanner"* might miss an FAQ phrased *"preventive maintenance for MRI machine"*.
- **Semantic search** compares embeddings using **cosine similarity**. Even with different words (*"breathing machine"* → *"ventilator"*, *"oxygen saturation"* → *"pulse oximeter"*, *"lab sterilizer won't heat up"* → *"autoclave fails to reach sterilization temperature"*), the closest vector is retrieved.

### What Is Hit-rate@3?
```text
Hit-rate@3 = (Queries where expected FAQ appears in top 3 / Total queries) × 100
```

## Vector Database Selection
- **Checked first:** PostgreSQL 18 is installed locally, but the **`pgvector` extension is not installed**, and Docker is not available on this machine.
- **Selected:** **Qdrant** (`qdrant-client 1.21.0`) in persistent local embedded mode (`QdrantClient(path="Day6/qdrant_storage")`), collection `hospital_equipment_faqs`, configured with `Distance.COSINE`.
- **Why:** It stores real vectors and payloads on disk, supports genuine cosine-similarity search (`query_points`), requires no external server or Docker installation, and leaves existing PostgreSQL installations untouched.

## Project Structure

```text
Day6/
├── embed.py                    # Generates local MiniLM embeddings & stores them in Qdrant
├── search.py                   # Natural-language CLI search returning top-3 FAQs + scores
├── evaluate.py                 # Runs 10 predefined queries & calculates hit-rate@3
├── data/
│   ├── faqs.json               # 50 distinct synthetic hospital equipment FAQs (FAQ001–FAQ050)
│   └── test_queries.json       # 10 paraphrased test queries finalized before evaluation
├── results/
│   └── evaluation_results.csv  # Actual hit-rate@3 evaluation output from Qdrant
├── tests/
│   ├── test_embeddings.py      # Dataset, Qdrant persistence, idempotency, dimension tests
│   └── test_search.py          # Top-3 ranking, error handling, and evaluation CSV tests
├── .gitignore                  # Excludes qdrant_storage/, model caches, and __pycache__/
├── requirements.txt            # Python dependencies
└── README.md                   # Assignment documentation
```

*(Note: `Day6/qdrant_storage/` is created locally when running `embed.py` and ignored by Git.)*

## Setup & Usage

### 1. Activate Virtual Environment & Install Dependencies
From the repository root (`D:\L&T INTERNSHIP`):

```powershell
.\.venv312\Scripts\Activate.ps1
python -m pip install -r Day6\requirements.txt
```

### 2. Generate & Store Embeddings (Qdrant)
Uses `sentence-transformers/all-MiniLM-L6-v2` (**384 dimensions**). Re-running skips recomputing vectors if the dataset and model have not changed; pass `--force` to rebuild.

```powershell
python Day6\embed.py
```

### 3. Semantic FAQ Search
```powershell
# Single query
python Day6\search.py --query "When should the hospital schedule routine servicing for its MRI scanner?"

# Interactive mode (type 'exit' or 'quit' to stop)
python Day6\search.py
```

### 4. Run Hit-rate@3 Evaluation
```powershell
python Day6\evaluate.py
```

### 5. Run Automated Unit Tests
```powershell
python -m pytest Day6\tests -v
```

## Dataset Description
- **`data/faqs.json`:** 50 distinct synthetic FAQs (`FAQ001`–`FAQ050`) covering MRI machines, CT scanners, X-ray machines, ventilators, patient monitors, ultrasound machines, preventive maintenance, calibration/inspections, downtime/troubleshooting, service requests/SLA, and safety/compliance.
- **`data/test_queries.json`:** 10 paraphrased natural-language queries (`Q01`–`Q10`) written and finalized **before** executing retrieval evaluation. No expected IDs were modified afterward.

## Actual Evaluation Results (Qdrant + `all-MiniLM-L6-v2`)
Executed against all **50 stored 384-D vectors** in `hospital_equipment_faqs` (saved in [`results/evaluation_results.csv`](results/evaluation_results.csv)):

| Query ID | Expected | Top-3 Retrieved IDs | Top-3 Cosine Scores | Result |
| :---: | :---: | :--- | :--- | :---: |
| Q01 | `FAQ001` | `FAQ001 \| FAQ006 \| FAQ002` | `0.6719 \| 0.5554 \| 0.5013` | HIT |
| Q02 | `FAQ002` | `FAQ002 \| FAQ005 \| FAQ001` | `0.7562 \| 0.5281 \| 0.4482` | HIT |
| Q03 | `FAQ007` | `FAQ007 \| FAQ003 \| FAQ013` | `0.7201 \| 0.5045 \| 0.3876` | HIT |
| Q04 | `FAQ010` | `FAQ010 \| FAQ008 \| FAQ048` | `0.7286 \| 0.4944 \| 0.4744` | HIT |
| Q05 | `FAQ014` | `FAQ014 \| FAQ017 \| FAQ002` | `0.6273 \| 0.4902 \| 0.4409` | HIT |
| Q06 | `FAQ019` | `FAQ019 \| FAQ017 \| FAQ018` | `0.4445 \| 0.2799 \| 0.2668` | HIT |
| Q07 | `FAQ024` | `FAQ024 \| FAQ023 \| FAQ003` | `0.6546 \| 0.5151 \| 0.4459` | HIT |
| Q08 | `FAQ042` | `FAQ042 \| FAQ027 \| FAQ026` | `0.7414 \| 0.2334 \| 0.1701` | HIT |
| Q09 | `FAQ036` | `FAQ036 \| FAQ049 \| FAQ002` | `0.5528 \| 0.3172 \| 0.3073` | HIT |
| Q10 | `FAQ039` | `FAQ039 \| FAQ023 \| FAQ045` | `0.6538 \| 0.3508 \| 0.3071` | HIT |

**Final Score:** **Hits = 10 / 10 | Hit-rate@3 = 100.0%** (every expected FAQ ranked **#1**).

## Limitations
1. **Small, clean evaluation set:** With 50 distinct FAQs and 10 test queries, achieving `100.0%` hit-rate@3 is encouraging but easier than a large, noisy enterprise knowledge base containing near-duplicate documents or multi-topic questions.
2. **Embedded Qdrant mode:** Local file-backed Qdrant (`QdrantClient(path=...)`) is ideal for single-user projects but locks the storage directory to one process at a time. Multi-user production deployments should run a networked Qdrant server or PostgreSQL with `pgvector`.
3. **No hybrid/keyword reranking:** Pure dense vector search can occasionally miss exact rare identifiers (such as asset IDs or error codes); combining BM25 keyword search with vector search (hybrid retrieval) is a common next step.
4. **No generative answers:** By design, this system returns stored FAQ text only and does not synthesize answers with an LLM.
