"""Mocked unit tests for Day 4 Claude streaming CLI chatbot.

All tests run locally without making live Anthropic API calls or modifying the
repository's real cost_log.csv.
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import anthropic
import pytest

DAY4_DIR = Path(__file__).resolve().parent.parent
if str(DAY4_DIR) not in sys.path:
    sys.path.insert(0, str(DAY4_DIR))

import chat  # noqa: E402
import hello_claude  # noqa: E402


class FakeStreamContext:
    """Minimal context manager emulating client.messages.stream()."""

    def __init__(
        self,
        chunks: list[str],
        model: str,
        input_tokens: int,
        output_tokens: int,
        fail_after_chunks: int | None = None,
        exception: Exception | None = None,
    ) -> None:
        self._chunks = chunks
        self._model = model
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self._fail_after_chunks = fail_after_chunks
        self._exception = exception

    def __enter__(self) -> FakeStreamContext:
        if self._exception is not None and self._fail_after_chunks is None:
            raise self._exception
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    @property
    def text_stream(self):
        for idx, chunk in enumerate(self._chunks):
            if self._fail_after_chunks is not None and idx == self._fail_after_chunks:
                raise self._exception  # type: ignore[misc]
            yield chunk

    def get_final_message(self):
        return SimpleNamespace(
            model=self._model,
            content=[SimpleNamespace(type="text", text="".join(self._chunks))],
            usage=SimpleNamespace(
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
            ),
        )


class FakeAnthropicClient:
    """Fake Anthropic client recording calls and returning queued stream/create responses."""

    def __init__(self, stream_queue=None, create_response=None) -> None:
        self.stream_queue = list(stream_queue or [])
        self.create_response = create_response
        self.recorded_stream_calls: list[dict[str, object]] = []
        self.recorded_create_calls: list[dict[str, object]] = []
        self.messages = SimpleNamespace(
            stream=self._stream,
            create=self._create,
        )

    def _stream(self, **kwargs):
        # Deep-copy messages list so later mutations don't overwrite the snapshot.
        snapshot = dict(kwargs)
        snapshot["messages"] = [dict(m) for m in kwargs["messages"]]
        self.recorded_stream_calls.append(snapshot)
        item = self.stream_queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def _create(self, **kwargs):
        snapshot = dict(kwargs)
        snapshot["messages"] = [dict(m) for m in kwargs["messages"]]
        self.recorded_create_calls.append(snapshot)
        return self.create_response


def _make_status_error(cls, status_code: int, message: str = "error"):
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status_code=status_code, request=request, json={"error": {"message": message}})
    return cls(message=message, response=response, body={"error": {"message": message}})


def _make_connection_error(message: str = "connection dropped"):
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.APIConnectionError(message=message, request=request)


def test_require_api_key_missing_or_placeholder(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="not configured"):
        chat.require_api_key()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "your_anthropic_api_key_here")
    with pytest.raises(ValueError, match="not configured"):
        chat.require_api_key()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-123")
    assert chat.require_api_key() == "sk-ant-test-123"


def test_load_env_from_dotenv_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=sk-ant-from-dotenv\nCLAUDE_MODEL=claude-haiku-5-5\n", encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_MODEL", raising=False)
    monkeypatch.setattr(chat, "BASE_DIR", tmp_path)

    chat.load_environment()
    assert chat.require_api_key() == "sk-ant-from-dotenv"
    assert chat.os.getenv("CLAUDE_MODEL") == "claude-haiku-5-5"


def test_pricing_and_cost_calculation(monkeypatch):
    monkeypatch.delenv("CLAUDE_INPUT_PRICE_PER_MTOK", raising=False)
    monkeypatch.delenv("CLAUDE_OUTPUT_PRICE_PER_MTOK", raising=False)

    # Sonnet 5.6: $2.00 / MTok input, $10.00 / MTok output
    in_rate, out_rate = chat.resolve_pricing("claude-sonnet-5-6")
    assert (in_rate, out_rate) == (2.00, 10.00)
    cost = chat.calculate_cost_usd(1500, 500, in_rate, out_rate)
    assert cost == pytest.approx(0.003 + 0.005)

    # Haiku 5.5 tiering: <= 100K vs > 100K input tokens
    assert chat.resolve_pricing("claude-haiku-5-5", input_tokens=1000) == (0.10, 0.50)
    assert chat.resolve_pricing("claude-haiku-5-5", input_tokens=150_000) == (0.50, 2.50)

    # Env override takes priority
    monkeypatch.setenv("CLAUDE_INPUT_PRICE_PER_MTOK", "3.50")
    monkeypatch.setenv("CLAUDE_OUTPUT_PRICE_PER_MTOK", "14.00")
    assert chat.resolve_pricing("custom-model") == (3.50, 14.00)


def test_hello_world_api_call_mocked(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-mock")
    monkeypatch.setenv("CLAUDE_MODEL", "claude-sonnet-5-6")

    fake_response = SimpleNamespace(
        model="claude-sonnet-5-6",
        content=[SimpleNamespace(type="text", text="Claude API connection confirmed.")],
        usage=SimpleNamespace(input_tokens=42, output_tokens=7),
    )
    fake_client = FakeAnthropicClient(create_response=fake_response)

    result = hello_claude.run_hello_world(client=fake_client)
    assert result["model"] == "claude-sonnet-5-6"
    assert result["reply"] == "Claude API connection confirmed."
    assert result["input_tokens"] == 42
    assert result["output_tokens"] == 7
    expected_cost = (42 / 1_000_000) * 2.00 + (7 / 1_000_000) * 10.00
    assert result["estimated_cost_usd"] == pytest.approx(expected_cost)
    assert fake_client.recorded_create_calls[0]["system"]


def test_streaming_multi_turn_history_and_csv_append(tmp_path):
    csv_path = tmp_path / "cost_log.csv"
    output = io.StringIO()
    client = FakeAnthropicClient(
        stream_queue=[
            FakeStreamContext(["Hello ", "intern!"], "claude-sonnet-5-6", 100, 20),
            FakeStreamContext(["Use ", "SELECT ", "statements."], "claude-sonnet-5-6", 140, 30),
        ]
    )
    inputs = iter(["", "Hi Claude", "How do I query SQL?", "exit"])

    totals = chat.run_chat_session(
        client=client,
        model="claude-sonnet-5-6",
        system_prompt="Be concise.",
        max_tokens=256,
        max_turns=5,
        cost_log_path=csv_path,
        input_fn=lambda _: next(inputs),
        output_stream=output,
    )

    assert totals.turns == 2
    assert totals.input_tokens == 240
    assert totals.output_tokens == 50
    expected_total = (240 / 1_000_000) * 2.00 + (50 / 1_000_000) * 10.00
    assert totals.estimated_cost_usd == pytest.approx(expected_total)

    # Verify streaming output contains assembled chunks and system prompt stayed separate
    text = output.getvalue()
    assert "Hello intern!" in text
    assert "Use SELECT statements." in text
    assert "Goodbye!" in text

    call1, call2 = client.recorded_stream_calls
    assert call1["system"] == "Be concise."
    assert call1["messages"] == [{"role": "user", "content": "Hi Claude"}]
    assert call2["system"] == "Be concise."
    assert call2["messages"] == [
        {"role": "user", "content": "Hi Claude"},
        {"role": "assistant", "content": "Hello intern!"},
        {"role": "user", "content": "How do I query SQL?"},
    ]

    # Run a second session to verify existing CSV records are preserved (append-only)
    client2 = FakeAnthropicClient(
        stream_queue=[FakeStreamContext(["Still here."], "claude-sonnet-5-6", 50, 10)]
    )
    inputs2 = iter(["Are you there?", "quit"])
    chat.run_chat_session(
        client=client2,
        model="claude-sonnet-5-6",
        cost_log_path=csv_path,
        input_fn=lambda _: next(inputs2),
        output_stream=io.StringIO(),
    )

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert list(rows[0].keys()) == chat.COST_LOG_COLUMNS
    assert [int(r["input_tokens"]) for r in rows] == [100, 140, 50]
    assert [int(r["output_tokens"]) for r in rows] == [20, 30, 10]


def test_max_turns_stop_condition(tmp_path):
    csv_path = tmp_path / "cost_log.csv"
    output = io.StringIO()
    client = FakeAnthropicClient(
        stream_queue=[
            FakeStreamContext(["Turn 1"], "claude-sonnet-5-6", 10, 5),
            FakeStreamContext(["Turn 2"], "claude-sonnet-5-6", 20, 5),
        ]
    )
    inputs = iter(["First", "Second", "Should never be read"])

    totals = chat.run_chat_session(
        client=client,
        model="claude-sonnet-5-6",
        max_turns=2,
        cost_log_path=csv_path,
        input_fn=lambda _: next(inputs),
        output_stream=output,
    )
    assert totals.turns == 2
    assert "Reached maximum conversation limit (2 turns)." in output.getvalue()


def test_retry_on_temporary_errors_then_success():
    sleep_calls: list[float] = []
    client = FakeAnthropicClient(
        stream_queue=[
            _make_status_error(anthropic.RateLimitError, 429, "rate limited"),
            _make_connection_error("transient network glitch"),
            FakeStreamContext(["Recovered!"], "claude-sonnet-5-6", 30, 12),
        ]
    )
    out = io.StringIO()
    text, usage = chat.stream_assistant_reply(
        client,
        [{"role": "user", "content": "test"}],
        model="claude-sonnet-5-6",
        system_prompt="sys",
        max_tokens=100,
        max_retries=3,
        output_stream=out,
        sleep_fn=sleep_calls.append,
    )
    assert text == "Recovered!"
    assert usage.input_tokens == 30
    assert len(client.recorded_stream_calls) == 3
    assert len(sleep_calls) == 2


def test_no_retry_on_authentication_or_bad_request_errors():
    for exc_cls, code in [(anthropic.AuthenticationError, 401), (anthropic.BadRequestError, 400)]:
        client = FakeAnthropicClient(stream_queue=[_make_status_error(exc_cls, code, "permanent")])
        sleep_calls: list[float] = []
        with pytest.raises(exc_cls):
            chat.stream_assistant_reply(
                client,
                [{"role": "user", "content": "test"}],
                model="claude-sonnet-5-6",
                system_prompt="sys",
                max_tokens=100,
                max_retries=3,
                output_stream=io.StringIO(),
                sleep_fn=sleep_calls.append,
            )
        assert len(client.recorded_stream_calls) == 1
        assert sleep_calls == []


def test_no_retry_after_partial_stream_output():
    mid_stream_err = _make_status_error(anthropic.InternalServerError, 500, "stream broke")
    client = FakeAnthropicClient(
        stream_queue=[
            FakeStreamContext(
                ["Partial ", "chunk"],
                "claude-sonnet-5-6",
                20,
                5,
                fail_after_chunks=1,
                exception=mid_stream_err,
            ),
            FakeStreamContext(["Should not run"], "claude-sonnet-5-6", 20, 5),
        ]
    )
    out = io.StringIO()
    sleep_calls: list[float] = []
    with pytest.raises(anthropic.InternalServerError):
        chat.stream_assistant_reply(
            client,
            [{"role": "user", "content": "test"}],
            model="claude-sonnet-5-6",
            system_prompt="sys",
            max_tokens=100,
            max_retries=3,
            output_stream=out,
            sleep_fn=sleep_calls.append,
        )
    # Output only received the first chunk and did NOT re-attempt the stream.
    assert out.getvalue() == "Partial "
    assert len(client.recorded_stream_calls) == 1
    assert sleep_calls == []


def test_failed_turn_does_not_corrupt_conversation_history(tmp_path):
    csv_path = tmp_path / "cost_log.csv"
    client = FakeAnthropicClient(
        stream_queue=[
            _make_status_error(anthropic.BadRequestError, 400, "bad input"),
            FakeStreamContext(["All good now."], "claude-sonnet-5-6", 25, 10),
        ]
    )
    inputs = iter(["Bad prompt", "Valid prompt", "exit"])
    out = io.StringIO()
    totals = chat.run_chat_session(
        client=client,
        model="claude-sonnet-5-6",
        cost_log_path=csv_path,
        input_fn=lambda _: next(inputs),
        output_stream=out,
    )
    assert totals.turns == 1
    assert "[Error] Invalid request" in out.getvalue()
    # Second request should contain only the valid prompt (no orphan failed user message)
    assert client.recorded_stream_calls[1]["messages"] == [{"role": "user", "content": "Valid prompt"}]
