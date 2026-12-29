"""Streaming CLI chatbot built with the official Anthropic Claude Messages API.

Features:
- Loads ANTHROPIC_API_KEY securely from .env using python-dotenv
- Streams responses incrementally via client.messages.stream()
- Maintains multi-turn conversation history with system prompt kept separate
- Tracks actual input/output tokens and estimates USD cost per call
- Appends usage & cost records safely to cost_log.csv
- Retries temporary failures (429, 5xx, connection/timeout) with Tenacity
  exponential backoff while avoiding duplicate retries after partial output
"""

from __future__ import annotations

import csv
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TextIO

import anthropic
from dotenv import load_dotenv
from tenacity import Retrying, stop_after_attempt, wait_exponential

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_COST_LOG_PATH = BASE_DIR / "cost_log.csv"
DEFAULT_MODEL = "claude-sonnet-5-6"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_MAX_TURNS = 20
DEFAULT_MAX_RETRIES = 3
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise technical assistant for an L&T engineering internship. "
    "Answer clearly and accurately."
)

COST_LOG_COLUMNS = [
    "timestamp",
    "model",
    "input_tokens",
    "output_tokens",
    "estimated_cost_usd",
]

EXIT_COMMANDS = {"exit", "quit"}

# Verified standard API pricing (USD per 1,000,000 tokens).
# Source: Anthropic pricing documentation (checked December 2026).
# Values can be overridden via CLAUDE_INPUT_PRICE_PER_MTOK and CLAUDE_OUTPUT_PRICE_PER_MTOK.
MODEL_PRICING_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),  # <= 100K input tokens; > 100K uses HAIKU_LONG_CONTEXT_RATE
}
HAIKU_5_5_LONG_CONTEXT_THRESHOLD = 100_000
HAIKU_5_5_LONG_CONTEXT_RATE = (0.50, 2.50)


@dataclass
class TurnUsage:
    """Token usage and estimated cost for a single API response."""

    timestamp: str
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


@dataclass
class SessionTotals:
    """Cumulative token and cost summary for the active CLI session."""

    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    records: list[TurnUsage] = field(default_factory=list)

    def add(self, usage: TurnUsage) -> None:
        self.turns += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.estimated_cost_usd += usage.estimated_cost_usd
        self.records.append(usage)


def load_environment() -> None:
    """Load environment variables from Day4/.env and fallback root .env without overriding."""
    day4_env = BASE_DIR / ".env"
    root_env = BASE_DIR.parent / ".env"
    if day4_env.exists():
        load_dotenv(day4_env, override=False)
    if root_env.exists():
        load_dotenv(root_env, override=False)


def require_api_key() -> str:
    """Return ANTHROPIC_API_KEY from environment or raise a clear ValueError."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key or api_key == "your_anthropic_api_key_here":
        raise ValueError(
            "ANTHROPIC_API_KEY is not configured. Copy Day4/.env.example to Day4/.env "
            "and set your real Anthropic API key before making live API calls."
        )
    return api_key


def _parse_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    return value


def _parse_optional_float_env(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc
    if value < 0:
        raise ValueError(f"Environment variable {name} must be >= 0, got {value}.")
    return value


def resolve_pricing(model: str, input_tokens: int = 0) -> tuple[float, float]:
    """Return (input_price_per_mtok, output_price_per_mtok) in USD.

    Checks optional environment overrides first, then falls back to verified
    Anthropic standard pricing for known models.
    """
    env_in = _parse_optional_float_env("CLAUDE_INPUT_PRICE_PER_MTOK")
    env_out = _parse_optional_float_env("CLAUDE_OUTPUT_PRICE_PER_MTOK")
    if env_in is not None and env_out is not None:
        return env_in, env_out
    if (env_in is None) != (env_out is None):
        raise ValueError(
            "Set both CLAUDE_INPUT_PRICE_PER_MTOK and CLAUDE_OUTPUT_PRICE_PER_MTOK together."
        )

    normalized = model.strip().lower()
    if normalized == "claude-haiku-5-5" and input_tokens > HAIKU_5_5_LONG_CONTEXT_THRESHOLD:
        return HAIKU_5_5_LONG_CONTEXT_RATE
    if normalized in MODEL_PRICING_USD_PER_MTOK:
        return MODEL_PRICING_USD_PER_MTOK[normalized]

    # Prefix match for dated snapshots (e.g. claude-sonnet-5-6-20260101)
    for known_model, rates in MODEL_PRICING_USD_PER_MTOK.items():
        if normalized.startswith(known_model):
            if known_model == "claude-haiku-5-5" and input_tokens > HAIKU_5_5_LONG_CONTEXT_THRESHOLD:
                return HAIKU_5_5_LONG_CONTEXT_RATE
            return rates

    raise ValueError(
        f"No verified pricing found for model {model!r}. "
        "Set CLAUDE_INPUT_PRICE_PER_MTOK and CLAUDE_OUTPUT_PRICE_PER_MTOK in your .env file."
    )


def calculate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_price_per_mtok: float,
    output_price_per_mtok: float,
) -> float:
    """Compute estimated USD API cost using Anthropic per-million-token pricing."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    input_cost = (input_tokens / 1_000_000) * input_price_per_mtok
    output_cost = (output_tokens / 1_000_000) * output_price_per_mtok
    return input_cost + output_cost


def ensure_cost_log(csv_path: Path = DEFAULT_COST_LOG_PATH) -> None:
    """Create cost_log.csv with headers if it does not exist or is empty."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(COST_LOG_COLUMNS)


def append_cost_log(usage: TurnUsage, csv_path: Path = DEFAULT_COST_LOG_PATH) -> None:
    """Append a single usage record to cost_log.csv without overwriting existing rows."""
    ensure_cost_log(csv_path)
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                usage.timestamp,
                usage.model,
                usage.input_tokens,
                usage.output_tokens,
                f"{usage.estimated_cost_usd:.8f}",
            ]
        )


def is_retryable_error(exc: BaseException) -> bool:
    """Return True only for temporary API/network failures safe to retry."""
    if isinstance(
        exc,
        (
            anthropic.RateLimitError,
            anthropic.APIConnectionError,
            anthropic.APITimeoutError,
            anthropic.InternalServerError,
        ),
    ):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


def format_api_error(exc: Exception) -> str:
    """Translate API and configuration errors into clear user-facing messages."""
    if isinstance(exc, anthropic.AuthenticationError):
        return "Authentication failed (HTTP 401). Please verify ANTHROPIC_API_KEY in Day4/.env."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "Permission denied (HTTP 403). Check your API key scopes and workspace access."
    if isinstance(exc, anthropic.BadRequestError):
        return f"Invalid request (HTTP 400): {exc.message}"
    if isinstance(exc, anthropic.NotFoundError):
        return f"Requested model or endpoint was not found (HTTP 404): {exc.message}"
    if isinstance(exc, anthropic.RateLimitError):
        return "Rate limit reached (HTTP 429). Retries exhausted; please wait and try again."
    if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return "Temporary network/connection failure reaching Anthropic API. Retries exhausted."
    if isinstance(exc, anthropic.InternalServerError):
        return "Anthropic server error (HTTP 5xx). Retries exhausted; please try again shortly."
    return f"Unexpected API error: {exc}"


def stream_assistant_reply(
    client: anthropic.Anthropic,
    messages: list[dict[str, str]],
    *,
    model: str,
    system_prompt: str,
    max_tokens: int,
    max_retries: int = DEFAULT_MAX_RETRIES,
    output_stream: TextIO | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> tuple[str, TurnUsage]:
    """Stream one assistant turn from Claude and return (full_text, TurnUsage).

    Temporary failures (HTTP 429, 5xx, connection/timeout) are retried with
    exponential backoff using Tenacity **only** if no text has been streamed yet,
    preventing duplicate partial responses in the terminal.
    """
    out = output_stream or sys.stdout
    emitted_any_text = False

    def should_retry(retry_state) -> bool:
        outcome = retry_state.outcome
        if outcome is None or not outcome.failed:
            return False
        if emitted_any_text:
            return False
        exc = outcome.exception()
        return exc is not None and is_retryable_error(exc)

    retrying_kwargs: dict[str, object] = {
        "stop": stop_after_attempt(max_retries),
        "wait": wait_exponential(multiplier=1, min=1, max=8),
        "retry": should_retry,
        "reraise": True,
    }
    if sleep_fn is not None:
        retrying_kwargs["sleep"] = sleep_fn

    def _call_stream() -> tuple[str, TurnUsage]:
        nonlocal emitted_any_text
        chunks: list[str] = []
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                if text:
                    emitted_any_text = True
                    chunks.append(text)
                    out.write(text)
                    out.flush()
            final_message = stream.get_final_message()

        full_text = "".join(chunks)
        input_tokens = int(final_message.usage.input_tokens)
        output_tokens = int(final_message.usage.output_tokens)
        resolved_model = final_message.model or model
        in_rate, out_rate = resolve_pricing(resolved_model, input_tokens=input_tokens)
        cost_usd = calculate_cost_usd(input_tokens, output_tokens, in_rate, out_rate)
        usage = TurnUsage(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            model=resolved_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost_usd,
        )
        return full_text, usage

    retryer = Retrying(**retrying_kwargs)
    return retryer(_call_stream)


def run_chat_session(
    *,
    client: anthropic.Anthropic | None = None,
    model: str | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_tokens: int | None = None,
    max_turns: int | None = None,
    max_retries: int | None = None,
    cost_log_path: Path = DEFAULT_COST_LOG_PATH,
    input_fn: Callable[[str], str] = input,
    output_stream: TextIO | None = None,
) -> SessionTotals:
    """Run an interactive multi-turn streaming CLI chat session."""
    out = output_stream or sys.stdout
    load_environment()

    selected_model = model or os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)
    selected_max_tokens = max_tokens if max_tokens is not None else _parse_int_env("CLAUDE_MAX_TOKENS", DEFAULT_MAX_TOKENS)
    selected_max_turns = max_turns if max_turns is not None else _parse_int_env("CHAT_MAX_TURNS", DEFAULT_MAX_TURNS)
    selected_max_retries = (
        max_retries if max_retries is not None else _parse_int_env("CHAT_MAX_RETRIES", DEFAULT_MAX_RETRIES)
    )

    if client is None:
        api_key = require_api_key()
        client = anthropic.Anthropic(api_key=api_key)

    ensure_cost_log(cost_log_path)
    history: list[dict[str, str]] = []
    totals = SessionTotals()

    out.write(f"Claude Streaming CLI Chatbot (model: {selected_model})\n")
    out.write(f"Type 'exit' or 'quit' to end (max {selected_max_turns} turns).\n\n")
    out.flush()

    while totals.turns < selected_max_turns:
        try:
            user_text = input_fn("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            out.write("\nEnding session.\n")
            break

        if not user_text:
            out.write("Please enter a message (or type 'exit' to quit).\n")
            out.flush()
            continue

        if user_text.lower() in EXIT_COMMANDS:
            out.write("Goodbye!\n")
            break

        history.append({"role": "user", "content": user_text})
        out.write("Claude: ")
        out.flush()

        try:
            assistant_text, usage = stream_assistant_reply(
                client,
                history,
                model=selected_model,
                system_prompt=system_prompt,
                max_tokens=selected_max_tokens,
                max_retries=selected_max_retries,
                output_stream=out,
            )
        except Exception as exc:
            # Remove the failed user turn so conversation history stays properly alternating.
            history.pop()
            out.write(f"\n[Error] {format_api_error(exc)}\n")
            out.flush()
            if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
                break
            continue

        history.append({"role": "assistant", "content": assistant_text})
        append_cost_log(usage, cost_log_path)
        totals.add(usage)

        out.write(
            f"\n[Tokens: in={usage.input_tokens}, out={usage.output_tokens} | "
            f"Cost: ${usage.estimated_cost_usd:.6f} | "
            f"Session total: ${totals.estimated_cost_usd:.6f}]\n\n"
        )
        out.flush()

    if totals.turns >= selected_max_turns:
        out.write(f"Reached maximum conversation limit ({selected_max_turns} turns).\n")

    out.write(
        "Session Summary -> "
        f"Turns: {totals.turns} | "
        f"Input tokens: {totals.input_tokens} | "
        f"Output tokens: {totals.output_tokens} | "
        f"Estimated total cost: ${totals.estimated_cost_usd:.6f}\n"
    )
    out.flush()
    return totals


def main() -> int:
    try:
        run_chat_session()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
