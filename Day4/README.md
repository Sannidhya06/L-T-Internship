# Day 4 – LLM APIs and Token Economics (Streaming CLI Chatbot)

**Assignment:** Day 4 – LLM APIs and Token Economics  
**Tech Stack:** Python 3.12, Anthropic Python SDK (`anthropic`), `python-dotenv`, `tenacity`, `pytest`

## Objective
Build a terminal-based streaming chatbot using the official Anthropic Claude Messages API that:
- Accepts interactive multi-turn user input and streams responses incrementally.
- Maintains conversation history with the system prompt kept separate.
- Tracks actual input/output token usage and calculates estimated USD API cost per call.
- Logs every successful call to `cost_log.csv` without overwriting previous entries.
- Retries temporary failures with exponential backoff while avoiding duplicate partial streams.

## Project Structure

```text
Day4/
├── chat.py             # Streaming CLI chatbot, token tracking, cost logger, retries
├── hello_claude.py     # Minimal Claude Messages API verification script
├── cost_log.csv        # Append-only CSV log (initialized with headers)
├── .env.example        # Placeholder configuration template (no secrets)
├── requirements.txt    # Required Python packages
├── tests/
│   └── test_chat.py    # Mocked unit tests covering streaming, history, cost, retries
└── README.md           # Documentation and usage guide
```

## Setup

### 1. Python Environment
From the repository root (`D:\L&T INTERNSHIP`), reuse the existing virtual environment:

```powershell
.\.venv312\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
python -m pip install -r Day4\requirements.txt
```

### 3. Configure the Anthropic API Key
Copy `Day4/.env.example` to `Day4/.env` and add your real API key:

```powershell
Copy-Item Day4\.env.example Day4\.env
```

Edit `Day4/.env`:

```env
ANTHROPIC_API_KEY=your_real_key_here
CLAUDE_MODEL=claude-sonnet-5-6
CLAUDE_MAX_TOKENS=1024
CHAT_MAX_TURNS=20
CHAT_MAX_RETRIES=3
```

- `Day4/.env` is ignored by `.gitignore` and must never be committed.
- Keys are loaded securely with `python-dotenv` and are never hard-coded or logged.

## Usage

### Verify Connectivity (Hello-World Request)
```powershell
python Day4\hello_claude.py
```

### Run the Streaming CLI Chatbot
```powershell
python Day4\chat.py
```

Type `exit` or `quit` (or press `Ctrl+C`) to end the session. Empty inputs are ignored.

### Run Automated Mocked Tests
```powershell
python -m pytest Day4\tests\test_chat.py -v
```

## How It Works

### Streaming
`chat.py` uses `client.messages.stream(...)` (Anthropic Messages API) as a context manager:
- Each text chunk from `stream.text_stream` is printed immediately with `flush=True`.
- After the stream finishes, `stream.get_final_message()` returns the accumulated `Message` object with exact `usage.input_tokens` and `usage.output_tokens`.

### Conversation History
- Messages are stored in a `history` list alternating `{"role": "user", "content": ...}` and `{"role": "assistant", "content": ...}`.
- The system prompt is passed separately via `system=...` on every request, never mixed into `messages`.
- If a turn fails, the failed user message is removed so history remains cleanly ordered.
- `CHAT_MAX_TURNS` prevents unbounded conversation loops.

### Token Tracking & Pricing
Actual token counts come from `final_message.usage` returned by the API. Cost is computed in USD with Anthropic's standard per-million-token formula:

```text
Input cost  = (input_tokens / 1,000,000) * input_price_per_mtok
Output cost = (output_tokens / 1,000,000) * output_price_per_mtok
Total cost  = Input cost + Output cost
```

Configured standard pricing (USD per 1M tokens, checked against Anthropic pricing docs in December 2026):

| Model | Input / MTok | Output / MTok |
| :--- | :---: | :---: |
| `claude-fable-5-2` | $8.00 | $40.00 |
| `claude-opus-5-6` / `5-5` | $4.00 | $20.00 |
| `claude-sonnet-5-6` / `5-5` | $2.00 | $10.00 |
| `claude-haiku-5-5` (≤100K input) | $0.10 | $0.50 |
| `claude-haiku-5-5` (>100K input) | $0.50 | $2.50 |

You can override rates for any custom or updated model via `CLAUDE_INPUT_PRICE_PER_MTOK` and `CLAUDE_OUTPUT_PRICE_PER_MTOK` in `.env`.

### Cost Logging (`cost_log.csv`)
Every successful API call appends one row with columns:
`timestamp,model,input_tokens,output_tokens,estimated_cost_usd`

- Missing or empty `cost_log.csv` is created automatically with headers.
- New calls are appended so prior session history is preserved across restarts.
- No API keys or message contents are logged.
- Cumulative token counts and estimated session cost are displayed after each turn and on exit.

### Retry & Error Handling
Uses Tenacity (`Retrying`, exponential backoff 1s–8s, configurable `CHAT_MAX_RETRIES`, default `3`):
- **Retried:** HTTP 429 (`RateLimitError`), HTTP 5xx (`InternalServerError`), `APIConnectionError`, `APITimeoutError`.
- **Not retried:** `AuthenticationError` (401), `PermissionDeniedError` (403), `BadRequestError` (400), `NotFoundError` (404).
- **Mid-stream safeguard:** If any text chunk has already been streamed to the terminal, retries are disabled so partial output is never repeated.

## Example Terminal Interaction *(Illustrative Format)*

```text
Claude Streaming CLI Chatbot (model: claude-sonnet-5-6)
Type 'exit' or 'quit' to end (max 20 turns).

You: Explain token economics in one sentence.
Claude: Token economics tracks how input and output token counts drive API cost and latency so you can balance model quality against budget.
[Tokens: in=38, out=24 | Cost: $0.000316 | Session total: $0.000316]

You: exit
Goodbye!
Session Summary -> Turns: 1 | Input tokens: 38 | Output tokens: 24 | Estimated total cost: $0.000316
```

## Example `cost_log.csv` Entry *(Illustrative Format)*

```csv
timestamp,model,input_tokens,output_tokens,estimated_cost_usd
2026-12-29T15:30:00+00:00,claude-sonnet-5-6,38,24,0.00031600
```

> **Note:** The repository's committed `Day4/cost_log.csv` contains only the header row until run with a real `ANTHROPIC_API_KEY`. No live API entries are fabricated.
