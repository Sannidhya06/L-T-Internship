"""Minimal hello-world verification script for the Anthropic Claude Messages API.

Loads ANTHROPIC_API_KEY from .env (or the environment), sends a single basic
Messages API request, and prints the reply along with actual token usage and
estimated USD cost.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from chat import (
    DEFAULT_MODEL,
    calculate_cost_usd,
    load_environment,
    require_api_key,
    resolve_pricing,
)


def run_hello_world(
    prompt: str = "Hello! Reply with one short sentence confirming the Claude API connection works.",
    model: str | None = None,
    client: anthropic.Anthropic | None = None,
) -> dict[str, object]:
    """Execute a single non-streaming Claude Messages API call and return metadata."""
    load_environment()
    api_key = require_api_key()
    selected_model = model or os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)
    api_client = client or anthropic.Anthropic(api_key=api_key)

    message = api_client.messages.create(
        model=selected_model,
        max_tokens=128,
        system="You are a concise assistant verifying API connectivity.",
        messages=[{"role": "user", "content": prompt}],
    )

    reply_parts = [block.text for block in message.content if getattr(block, "type", None) == "text"]
    reply_text = "".join(reply_parts)
    input_tokens = int(message.usage.input_tokens)
    output_tokens = int(message.usage.output_tokens)
    input_rate, output_rate = resolve_pricing(selected_model, input_tokens=input_tokens)
    cost_usd = calculate_cost_usd(input_tokens, output_tokens, input_rate, output_rate)

    return {
        "model": message.model,
        "reply": reply_text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost_usd,
    }


def main() -> int:
    try:
        result = run_hello_world()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except anthropic.AuthenticationError:
        print("Authentication failed: verify ANTHROPIC_API_KEY in your .env file.", file=sys.stderr)
        return 1
    except anthropic.BadRequestError as exc:
        print(f"Invalid API request: {exc}", file=sys.stderr)
        return 1
    except anthropic.APIError as exc:
        print(f"Anthropic API error: {exc}", file=sys.stderr)
        return 1

    print(f"Model: {result['model']}")
    print(f"Reply: {result['reply']}")
    print(f"Input tokens: {result['input_tokens']}")
    print(f"Output tokens: {result['output_tokens']}")
    print(f"Estimated cost (USD): ${result['estimated_cost_usd']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
