# Week 1 Artifact Tracker

**Exit Check Requirement:** At least **4 out of 6** Week 1 artifacts completed.  
**Verification Basis:** Actual repository files and GitHub Pull Request history on `https://github.com/Sannidhya06/L-T-Internship` as of 2026-12-29 (`origin/main` commit `d956ed8`).

---

## Six Expected Week 1 Artifacts

| # | Day / Activity | Assignment Name | Required Deliverables | Actual Files Found | Completion Status | GitHub PR Status | Missing Items / Blockers |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Day 1 | Python & Git Setup | Python practice scripts, README, `.gitignore`, `.env.example` | `test_python.py`, `student_marks.py`, `README.md`, `.gitignore`, `.env.example`, `.vscode/settings.json` | **Complete** | [PR #1](https://github.com/Sannidhya06/L-T-Internship/pull/1) (`MERGED`), [PR #2](https://github.com/Sannidhya06/L-T-Internship/pull/2) (`MERGED`) | None |
| 2 | Day 2 | AMC Ticket Validator | Pydantic models, CSV loader, tests, pytest report | `AMC_Ticket_Validator/src/tickets/models.py`, `loader.py`, `data/tickets.csv`, `tests/test_tickets.py`, `pytest-report.txt` (6 passed), `requirements.txt`, `main.py` (empty) | **Complete (minor cleanup note)** | [PR #3](https://github.com/Sannidhya06/L-T-Internship/pull/3) (`MERGED`) | `main.py` is empty (0 bytes); tests run on Python 3.14 instead of `.venv312`. |
| 3 | Day 3 | TrustGuard / OpsPilot – Data Wrangling & SQL | Synthetic CSV, pandas EDA, PostgreSQL schema/load, `queries.sql` (10 queries), `EXPLAIN`, `insights.md`, README | `Day3/data/vendor_payments.csv`, `scripts/generate_data.py`, `scripts/explore_data.py`, `sql/schema.sql`, `sql/load_data.sql`, `sql/queries.sql`, `sql/indexing_explain.sql`, `insights.md`, `README.md` | **Complete** | [PR #4](https://github.com/Sannidhya06/L-T-Internship/pull/4) (`MERGED`) | Verified on isolated PostgreSQL 18.4 cluster; all 10 queries passed. |
| 4 | Day 4 | LLM APIs & Token Economics – Streaming Chatbot | `chat.py`, `cost_log.csv`, `.env.example`, `requirements.txt`, `README.md`, tests | `Day4/chat.py`, `hello_claude.py`, `cost_log.csv` (header only), `.env.example`, `requirements.txt`, `tests/test_chat.py` (10 mocked tests passed), `README.md` | **Code Complete / Live API Pending** | [PR #5](https://github.com/Sannidhya06/L-T-Internship/pull/5) (`MERGED`) | Requires real `ANTHROPIC_API_KEY` for live call verification and populating real rows in `cost_log.csv`. |
| 5 | Day 5 | Structured Outputs & Prompt Engineering – Ticket Triager | `schemas.py`, `triager.py`, `evaluator.py`, `prompts/v1.txt` & `v2.txt`, 20-sample data + ground truth, results CSVs, tests, README | `Day5/schemas.py`, `triager.py`, `evaluator.py`, `prompts/v1.txt`, `prompts/v2.txt`, `data/complaints.csv` (20 rows), `data/ground_truth.csv` (20 rows), `results/accuracy.csv` & `evaluation_details.csv` (headers only), `tests/` (18 mocked tests passed), `.env.example`, `requirements.txt`, `README.md` | **Code Complete / Live Eval Pending** | [PR #6](https://github.com/Sannidhya06/L-T-Internship/pull/6) (`MERGED`) | Requires real `ANTHROPIC_API_KEY` to execute live `v1` vs `v2` evaluation on the 20 samples. |
| 6 | Week 1 Wrap-Up | Quiz, Blog & Retrospective | Official Quiz 1, technical blog draft (400–600 words), Start/Stop/Continue retrospective, revision notes, tracker, Excel log | `Week1/revision_notes.md`, `quiz_practice.md`, `blog_week1.md`, `retrospective.md`, `week1_artifact_tracker.md`, `excel_log_entry.md` | **Documentation Complete / Official Quiz Pending** | Open PR created in this task | Official external **Quiz 1** must be taken manually; **blog** is a draft (not published externally). |

---

## Summary Against the 4-of-6 Exit Check
- **Fully verified & merged end-to-end (no blockers):** **3 of 6** (Day 1, Day 2, Day 3).
- **Implementation complete & merged, pending live API key verification:** **2 of 6** (Day 4, Day 5 — all mocked tests pass and PRs #5 & #6 are merged).
- **Week 1 Wrap-Up documentation complete, pending manual Quiz 1 submission:** **1 of 6**.
- **Action needed to finalize all 6 cleanly:**
  1. Add a real `ANTHROPIC_API_KEY` locally (in untracked `.env`) and run:
     - `.\.venv312\Scripts\python.exe Day4\hello_claude.py` (and a brief `chat.py` session to record real rows in `cost_log.csv`).
     - `.\.venv312\Scripts\python.exe Day5\evaluator.py --version both` (to populate real `v1` vs `v2` scores in `results/accuracy.csv`).
  2. Manually complete and submit the official **Quiz 1** when shared by your coordinator.
  3. Review and optionally publish `Week1/blog_week1.md` on your chosen platform (after filling any live Week 1 results if desired).
