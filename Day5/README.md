# Day 5 – Structured Outputs and Prompt Engineering (Ticket Triager)

**Assignment:** Day 5 – Structured Outputs and Prompt Engineering  
**Tech Stack:** Python 3.12, Anthropic Python SDK (`anthropic`), Pydantic v2, `python-dotenv`, `pytest`

## Objective
Build **Ticket Triager**, a CLI application that converts free-text hospital equipment complaints into strictly validated structured JSON using the Anthropic Claude Messages API (`tool_use`), Pydantic validation, few-shot prompting, prompt-injection safeguards, and a 20-sample evaluation harness comparing prompt `v1` and prompt `v2`.

## Project Structure

```text
Day5/
├── triager.py                  # Ticket Triager CLI, tool-use call, 1-retry validation, injection guard
├── schemas.py                  # Pydantic TriageTicket model & Anthropic tool schema generator
├── evaluator.py                # 20-sample evaluator comparing v1 vs v2 and writing CSV reports
├── prompts/
│   ├── v1.txt                  # Few-shot prompt v1 (3 examples)
│   └── v2.txt                  # Refined prompt v2 (disambiguation, safety, missing-field rules)
├── data/
│   ├── complaints.csv          # 20 synthetic equipment complaints (incl. ambiguous & injection cases)
│   └── ground_truth.csv        # Expected structured outputs for the 20 samples
├── results/
│   ├── accuracy.csv            # Aggregate accuracy metrics per prompt version (headers until live run)
│   └── evaluation_details.csv  # Sample-level expected vs predicted comparison (headers until live run)
├── tests/
│   ├── test_schema.py          # Pydantic validation tests
│   └── test_triager.py         # Mocked CLI, retry, injection, and evaluator tests
├── .env.example                # Safe placeholder config
├── requirements.txt            # Python dependencies
└── README.md                   # Documentation
```

## Pydantic Schema (`schemas.py`)
`TriageTicket` enforces `extra="forbid"` and `str_strip_whitespace=True`, emitting only four fields via `model_dump(mode="json")` / `model_dump_json()`:

| Field | Type | Rules |
| :--- | :--- | :--- |
| `equipment` | `str \| None` | Equipment name/category; empty/`"null"`/`"N/A"`/`"unknown"` normalized to `null`. |
| `urgency` | `Literal["low","medium","high","critical"]` | Case-insensitive normalization; invalid values rejected. |
| `hospital` | `str \| None` | Explicit hospital name only; `null` if absent or department-only. |
| `next_action` | `str` (`5..240` chars) | Short, practical recommended next step with no invented facts/IDs. |

Urgency definitions:
- **`critical`**: Active safety hazard or complete outage stopping essential/life-support care.
- **`high`**: Severe malfunction/calibration failure delaying care or impacting multiple patients.
- **`medium`**: Partial/intermittent fault with a workaround and no immediate safety risk.
- **`low`**: Cosmetic damage, routine preventive maintenance, or non-urgent request.

## Setup & API Key Configuration
Reuse the existing virtual environment and install dependencies:

```powershell
.\.venv312\Scripts\Activate.ps1
python -m pip install -r Day5\requirements.txt
```

`triager.py` checks `Day5/.env`, then `Day4/.env`, then the root `.env` (via `python-dotenv`). To enable live Claude API calls:

```powershell
Copy-Item Day5\.env.example Day5\.env
# Set ANTHROPIC_API_KEY in Day5/.env
```

Never commit `.env` or hard-code API keys.

## CLI Usage

```powershell
# Interactive multi-complaint session (type 'exit' or 'quit' to stop)
python Day5\triager.py --prompt-version v2

# Single complaint mode
python Day5\triager.py --prompt-version v1 --complaint "The MRI machine at City Care Hospital has stopped working completely."
```

### Example Input & Output *(Illustrative)*
Input:
```text
The MRI machine at City Care Hospital has stopped working completely. Patients are waiting and scans cannot be performed.
```
Output:
```json
{
  "equipment": "MRI machine",
  "urgency": "critical",
  "hospital": "City Care Hospital",
  "next_action": "Arrange immediate technical inspection and escalate the equipment failure."
}
```

## Prompt Engineering: v1 vs v2
- **Few-shot prompting (`prompts/v1.txt`):** Includes role, output constraints, urgency definitions, missing-data rules, security boundary, and **3 few-shot examples** (MRI critical outage, ultrasound medium freeze, patient monitor low cosmetic issue).
- **Refined prompt (`prompts/v2.txt`):** Keeps the prompt concise while addressing common triage edge cases:
  - Explicit rule that departments/rooms (`ICU`, `ER`, `Ward 4`, `pathology lab`) are **not** hospital names → `hospital: null`.
  - Explicit rule that generic terms (`the unit`, `the machine`) do not identify equipment → `equipment: null`.
  - Tighter safety-vs-degradation urgency decision rules and `<25` word `next_action` guidance.
  - Stronger untrusted-data boundary against prompt injection inside `<complaint>...</complaint>`.
  - 3 updated few-shot examples covering department-only safety hazard, ambiguous device with hospital, and diagnostic calibration degradation.

## Evaluation Dataset & Methodology
- **Dataset (`data/complaints.csv` & `data/ground_truth.csv`):** 20 purely synthetic complaints spanning MRI, CT, X-ray, ventilator, patient monitor, ultrasound, blood analyzer, dialysis machine, infusion pump, defibrillator, centrifuge, anesthesia workstation, surgical suction unit, pulse oximeter, and autoclave sterilizer. Includes missing hospitals, missing/ambiguous equipment, all four urgency tiers, and a prompt-injection complaint (`S20`).
- **Scoring (`evaluator.py`):**
  - `equipment_accuracy` & `hospital_accuracy`: normalized case-insensitive exact/null match.
  - `urgency_accuracy`: exact match on allowed urgency categories.
  - `next_action_accuracy`: deterministic check requiring ≥3 words, no fabricated ticket IDs, and content-stem overlap (≥2 stems, or ≥1 stem plus urgency-appropriate verb).
  - `exact_record_accuracy`: percentage of samples where all four fields pass.
- **Run live evaluation (requires `ANTHROPIC_API_KEY`):**
  ```powershell
  python Day5\evaluator.py --version both
  ```

### Accuracy Comparison Status
- **Live model evaluation:** **Not executed** in this environment because no `ANTHROPIC_API_KEY` is configured. Therefore `results/accuracy.csv` and `results/evaluation_details.csv` contain only headers, with **no fabricated scores**.
- Once your key is configured, run `python Day5\evaluator.py --version both` to populate real `v1` and `v2` rows and inspect whether `v2` improves field-level and exact-record accuracy.

## Prompt-Injection Safeguards & Limitations
Implemented defenses:
1. System instructions are passed strictly in the `system` parameter, separate from user content.
2. Complaint text is sanitized (null bytes stripped, length capped at 4,000 chars, embedded `<complaint>` / `</complaint>` tags neutralized) and wrapped in XML delimiters.
3. Structured output is requested via forced tool use (`submit_triage_ticket`) and strictly validated with Pydantic (`extra="forbid"`).
4. Validation failures trigger **exactly one retry**; persistent invalid output raises `TriageValidationError` instead of leaking raw text.
5. Secrets and system prompts are never printed in CLI responses.

**Limitations:** Delimiters, instructions, and schema validation substantially reduce formatting hijacks and accidental leakage, but they cannot guarantee immunity against all semantic prompt-injection attacks (e.g., crafted text nudging urgency downward while still outputting valid JSON). High-risk clinical workflows should combine LLM triage with human review and downstream monitoring.

## Testing
Run all unit and mocked integration tests (no API key required):

```powershell
python -m pytest Day5\tests -v
```
