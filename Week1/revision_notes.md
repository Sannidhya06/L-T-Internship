# Week 1 Revision Notes – L&T AI Engineering Internship

**Scope:** Days 1–5 (Python, Git, Data Validation, SQL/PostgreSQL, LLM APIs, Token Economics, Structured Outputs & Prompt Engineering)  
**Repository:** `https://github.com/Sannidhya06/L-T-Internship`

---

## Day 1 – Python Fundamentals and Git/GitHub Workflow

### Key Concepts
- **Python fundamentals:** Variables, arithmetic operators, lists, built-in functions (`sum()`, `len()`), and reusable functions with `def` and `return` (practiced in `test_python.py` and `student_marks.py`).
- **Virtual environments:** Isolated Python environments (`.venv312`, created with `py -3.12 -m venv .venv312`) prevent package version conflicts across projects. Activate on Windows PowerShell using `.\.venv312\Scripts\Activate.ps1`.
- **Git & GitHub workflow:**
  - `git checkout -b <branch>` creates a feature branch so `main` stays clean.
  - `git add`, `git commit -m "..."`, and `git push -u origin <branch>` save and publish changes.
  - **Pull Requests (PRs)** enable code review before merging changes into `main`.
- **Repository organization:** `.gitignore` prevents committing `.venv/`, `__pycache__/`, `*.pyc`, and `.env` secrets. `.env.example` documents required environment variables safely.

### Example from Day 1 (`student_marks.py`)
```python
def calculate_average(marks):
    total = sum(marks)
    average = total / len(marks)
    return average
```

### Common Quiz / Interview Questions
1. Why do we work on feature branches instead of committing directly to `main`?
2. What is the difference between `.env` and `.env.example`?
3. Why should `.venv/` be listed in `.gitignore`?

---

## Day 2 – AMC Ticket Validator (Data Validation & Testing)

### Actual Implementation in Repository (`AMC_Ticket_Validator/`, PR #3)
- **`src/tickets/models.py`:** Defines a `TicketStatus` string `Enum` (`OPEN`, `IN_PROGRESS`, `CLOSED`) and a `Ticket` Pydantic `BaseModel` with `ticket_id: int = Field(gt=0)`, `customer_name`, `service_date: date`, `issue_description`, and `status: TicketStatus`. A `@field_validator` rejects blank whitespace-only text.
- **`src/tickets/loader.py`:** Reads CSV rows using `csv.DictReader`, detects unexpected extra columns (`None in row`), validates each row with `Ticket(**row)`, logs info/errors using Python's `logging` module, and separates `valid_tickets` from `invalid_rows`.
- **`tests/test_tickets.py` & `pytest-report.txt`:** Verifies valid CSV parsing, missing required field, invalid date, invalid enum status, and empty CSV handling (**6 passed in 0.13s** including `test_sample.py::test_add`).
- **Tools used:** Python, Pydantic, `csv`, `logging`, and `pytest`. *(Note: `AMC_Ticket_Validator/main.py` exists as an empty placeholder file.)*

### Common Quiz / Interview Questions
1. What exception does Pydantic raise when validation fails? (`ValidationError`)
2. Why use `Enum` or `Literal` for status fields instead of a plain `str`?
3. Why is `tmp_path` useful in `pytest` tests that read CSV files?

---

## Day 3 – TrustGuard / OpsPilot: Data Wrangling and SQL

### Actual Implementation in Repository (`Day3/`, PR #4)
- **pandas exploration (`scripts/explore_data.py`):** Loads `data/vendor_payments.csv` (184 synthetic rows, 10 columns, INR) using `pd.read_csv(..., parse_dates=...)`, inspects `.shape`, `.dtypes`, `.isna().sum()`, duplicates, `.describe()`, `.groupby()`, and `df.merge()` with vendor metadata.
- **PostgreSQL schema & load (`sql/schema.sql`, `sql/load_data.sql`):** Creates `vendor_payments` with `PRIMARY KEY`, `NUMERIC(12, 2)`, `CHECK` constraints (`payment_amount > 0`, valid statuses, `due_date >= invoice_date`, paid/unpaid `payment_date` consistency), and bulk-loads via `\copy ... NULL ''`. Verified on **PostgreSQL 18.4** (49 NULL `payment_date`, 6 NULL `payment_method`).
- **Core SQL clauses:**
  - `SELECT` / `WHERE`: Choose columns and filter individual rows before grouping.
  - `JOIN`: Combine rows across related tables by matching keys.
  - `GROUP BY` / `HAVING`: Aggregate rows (`SUM`, `AVG`, `COUNT`) and filter *grouped* results with `HAVING`.
  - **`ROW_NUMBER() OVER (PARTITION BY vendor_id, invoice_number ...)`**: Numbers duplicate occurrences per invoice so duplicates (`row_num > 1`) can be flagged without collapsing rows.
  - Other window functions used: `LAG()` (month-over-month spend change) and running `SUM() OVER (...)`.
- **Indexes & `EXPLAIN (ANALYZE, BUFFERS)` (`sql/indexing_explain.sql`):**
  - Created B-tree indexes on `(vendor_id)` and `(vendor_id, invoice_number)`.
  - On 184 rows (only **3 heap pages**), PostgreSQL's default planner correctly kept `Seq Scan` because scanning 3 cached pages is cheaper than reading an index + heap. Under `SET LOCAL enable_seqscan = off`, it switched to `Bitmap Index Scan → Bitmap Heap Scan`, confirming the indexes are valid for larger production tables.
- **Key business results (`insights.md`):** Top 3 vendors represent **58.33%** of ₹49.38M total spend; **6 duplicate invoice numbers** (4 paid twice = ₹1.00M duplicate payouts); March peak of ₹9.38M; **28.15%** of paid invoices settled late.

### Common Quiz / Interview Questions
1. What is the difference between `WHERE` and `HAVING` in SQL?
2. How does `ROW_NUMBER()` differ from `GROUP BY` when detecting duplicate invoices?
3. Why might PostgreSQL ignore a newly created B-tree index on a small table?

---

## Day 4 – LLM APIs and Token Economics

### Actual Implementation in Repository (`Day4/`, PR #5)
- **Anthropic Messages API (`hello_claude.py`, `chat.py`):** Uses the current `anthropic` SDK (`2.25.0`) with `ANTHROPIC_API_KEY` loaded securely via `python-dotenv` (never hard-coded or logged). Model is configurable via `CLAUDE_MODEL` (default `claude-sonnet-5-6`).
- **System vs user prompts:** System instructions stay separate in the `system=...` parameter; user and assistant turns alternate inside `messages=[...]`.
- **Conversation history:** Appending each `user` and completed `assistant` message preserves context across turns. Failed turns pop the orphan user message to keep history valid.
- **Streaming:** `client.messages.stream(...)` yields incremental text via `stream.text_stream`, printed immediately with `flush=True`. Calling `stream.get_final_message()` returns the full message object with exact token usage (`usage.input_tokens`, `usage.output_tokens`).
- **Token economics:** Output tokens typically cost more than input tokens (5× ratio across standard Claude tiers). Cost formula:
  ```text
  Input cost  = (input_tokens / 1,000,000) * input_price_per_mtok
  Output cost = (output_tokens / 1,000,000) * output_price_per_mtok
  Total cost  = Input cost + Output cost
  ```
  Verified December 2026 rates configured in `chat.py` (overridable via `.env`): Sonnet 5.6/5.5 = $2/$10, Opus 5.6/5.5 = $4/$20, Haiku 5.5 = $0.10/$0.50 (≤100K input), Fable 5.2 = $8/$40 per million tokens.
- **CSV logging (`cost_log.csv`):** Append-only log recording `timestamp,model,input_tokens,output_tokens,estimated_cost_usd` without secrets.
- **Retries with Tenacity:** Exponential backoff (1s–8s, max 3 attempts) for temporary errors (`429`, `5xx`, connection/timeout). Permanent errors (`401`, `403`, `400`, `404`) are **never** retried, and retries are disabled once partial text has been streamed so output is not duplicated.
- **Testing status:** 10/10 mocked `pytest` tests passed; live API test awaits an `ANTHROPIC_API_KEY`.

### Common Quiz / Interview Questions
1. Why is streaming better for CLI/chat UX even though total generation time is similar?
2. Which HTTP errors should you retry with exponential backoff, and which should you fail immediately on?
3. Why should a streaming chatbot avoid retrying after emitting partial chunks to stdout?

---

## Day 5 – Structured Outputs and Prompt Engineering

### Actual Implementation in Repository (`Day5/`, PR #6)
- **Pydantic schema (`schemas.py`):** `TriageTicket` (`extra="forbid"`, `str_strip_whitespace=True`) validates four required fields: `equipment` (`str | None`), `urgency` (`Literal["low", "medium", "high", "critical"]`), `hospital` (`str | None`), and `next_action` (`5..240` chars). `model_dump(mode="json")` / `model_dump_json()` emit strictly those four fields.
- **Forced tool use (`triager.py`):** Passes `build_triage_tool_definition()` and `tool_choice={"type": "tool", "name": "submit_triage_ticket"}` to Claude's Messages API so output conforms to the JSON schema, then validates with `TriageTicket.model_validate(...)` and retries **exactly once** if invalid.
- **Few-shot prompting (`prompts/v1.txt` vs `prompts/v2.txt`):**
  - `v1.txt`: Role, rules, urgency definitions, missing-data guidance, and 3 few-shot examples (MRI critical, ultrasound medium, patient monitor low).
  - `v2.txt`: Refines department-only vs hospital rules (`ICU` → `hospital: null`), generic/ambiguous equipment rules (`the unit` → `equipment: null`), tighter safety urgency tiers, concise `<25`-word `next_action`, stronger injection boundary, and 3 updated examples.
- **20-sample evaluation (`data/`, `evaluator.py`, `results/`):** Scores field-level accuracy (`equipment`, `urgency`, `hospital`, `next_action`) and exact-record accuracy across 20 synthetic complaints including missing hospitals, ambiguous devices, all 4 urgencies, and a prompt-injection complaint (`S20`).
- **Prompt-injection safeguards:** Separates `system` prompt from user content, strips null bytes, caps length (4,000 chars), neutralizes embedded `<complaint>`/`</complaint>` tags, validates output strictly with Pydantic, and avoids printing secrets. Delimiters and validation reduce risk but cannot stop every semantic attack.
- **Testing status:** 18/18 unit & mocked `pytest` tests passed; live v1/v2 accuracy evaluation awaits an `ANTHROPIC_API_KEY` (`results/accuracy.csv` holds headers only, no fabricated scores).

### Common Quiz / Interview Questions
1. Why is `extra="forbid"` useful when validating LLM-generated structured outputs?
2. What is the difference between zero-shot and few-shot prompting?
3. Why should untrusted complaint text be placed inside delimiters and separated from the `system` prompt?
