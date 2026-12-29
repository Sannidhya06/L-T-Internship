# Week 1 Group Retrospective – Start / Stop / Continue

> **Note:** No feedback statements from other group members were invented. Section 1 offers constructive team suggestions for discussion, Section 2 records my personal retrospective based on actual Week 1 work, and Section 3 provides a blank template for teammates to add their own notes.

---

## 1. Suggested Group-Level Retrospective

### START
- **Share blockers early and review each other's PRs on the same day.** Posting environment issues (like missing API keys or local database setup differences) in the group channel early—and doing a quick peer check on open PRs—prevents last-minute bottlenecks before deadlines.

### STOP
- **Waiting until the end of the day to verify deliverables and Git hygiene.** Catching untracked files, wrong branches, missing `.env` safeguards, or failing tests late increases rework and risks rushing PR submissions.

### CONTINUE
- **Using feature branches, Pull Requests, and automated tests for every assignment.** Keeping `main` protected and verifying code with `pytest` and SQL checks made Week 1 progress traceable and easy to review.

---

## 2. Personal Retrospective (Sannidhya)

### START
- Configure `ANTHROPIC_API_KEY` locally in an untracked `.env` file ahead of LLM assignments so live API tests and prompt evaluations (`v1` vs `v2`) can run immediately after mocked tests pass.
- Update the daily Excel log right after opening each PR, pasting the plain `https://...` URL to avoid formatting mismatches.

### STOP
- Leaving placeholder files uncleaned (for example, keeping an empty `AMC_Ticket_Validator/main.py` without documenting its purpose) and mixing different local Python environments (Python 3.14 was recorded in Day 2's pytest report while `.venv312` is documented in the root README).

### CONTINUE
- Writing realistic mocked `pytest` tests and being transparent when live verification is pending (never fabricating API outputs, evaluation scores, or query speedups).
- Separating each day's deliverables cleanly into dedicated folders and PRs (`#1` through `#6`).

---

## 3. Team Member Contributions *(Template – Add Your Own Feedback)*

| Member Name | START | STOP | CONTINUE |
| :--- | :--- | :--- | :--- |
| *(Add name)* | *(One thing to start doing)* | *(One thing to stop doing)* | *(One thing to continue doing)* |
| *(Add name)* | *(One thing to start doing)* | *(One thing to stop doing)* | *(One thing to continue doing)* |
| *(Add name)* | *(One thing to start doing)* | *(One thing to stop doing)* | *(One thing to continue doing)* |
