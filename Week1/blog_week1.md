# What I Built in My First Week of AI Engineering Internship

During my first week as an AI engineering intern at L&T, I focused on building strong engineering fundamentals before jumping into complex AI workflows. Looking back at my GitHub history, each day built directly on the previous one, moving from basic Python scripts to data validation, SQL analytics, streaming LLM apps, and structured output pipelines.

I started Day 1 by setting up an isolated Python 3.12 virtual environment and practicing core functions and arithmetic in `test_python.py` and `student_marks.py`. More importantly, I learned to treat Git seriously: working on feature branches, keeping `.env` secrets out of commits with `.gitignore`, and submitting changes through Pull Requests rather than pushing straight to `main`.

On Day 2, I built the `AMC_Ticket_Validator` package using Pydantic, CSV parsing, logging, and `pytest`. Separating valid tickets from malformed rows taught me why explicit validation rules matter when ingesting messy real-world inputs. Writing automated tests for missing fields, invalid dates, and bad enum values gave me confidence that edge cases fail loudly instead of silently.

Day 3 shifted to data wrangling and SQL for TrustGuard / OpsPilot. Since no vendor-payments CSV existed in the repo, I generated a synthetic 184-row dataset, explored missing values and duplicates with `pandas`, and loaded it into PostgreSQL 18.4 with `CHECK` constraints and proper `NULL` handling. I then wrote ten analytical SQL queries, including duplicate invoice detection with `ROW_NUMBER() OVER (PARTITION BY ...)`, late-payment tracking, and monthly window trends. One honest lesson stood out during `EXPLAIN (ANALYZE, BUFFERS)` testing: after adding B-tree indexes, PostgreSQL still chose a `Seq Scan` because 184 rows fit in just three heap pages. Checking actual plans reminded me not to assume optimizations without measuring them.

On Day 4, I moved into LLM APIs and token economics by building a streaming CLI chatbot with the official Anthropic Messages API, `python-dotenv`, and Tenacity retries. Streaming responses incrementally makes terminal tools much more responsive, while tracking actual `input_tokens` and `output_tokens` into an append-only `cost_log.csv` made API pricing concrete—especially seeing how output tokens cost five times more than input tokens. I also handled temporary failures with exponential backoff while disabling retries after partial output to avoid duplicate text.

On Day 5, I built Ticket Triager, combining forced tool use, strict Pydantic schemas, few-shot prompts (`v1` and `v2`), prompt-injection delimiter sanitization, and a 20-sample evaluation harness. Here is the core schema rule from `Day5/schemas.py` that keeps outputs strictly constrained:

```python
class TriageTicket(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    equipment: str | None = None
    urgency: UrgencyLevel
    hospital: str | None = None
    next_action: str = Field(min_length=5, max_length=240)
```

One practical challenge in Days 4 and 5 was not having a live `ANTHROPIC_API_KEY` configured in my local environment yet. Instead of skipping verification or faking metrics, I wrote thorough mocked `pytest` suites—10 tests for Day 4 and 18 for Day 5—and left result logs clean with headers only until live API runs can happen.

My biggest lesson from Week 1 is that reliable AI engineering depends on boring, disciplined habits: clean branches, strict schemas, honest testing, and measuring real behavior.
