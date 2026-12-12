"""Optional Langfuse tracing for the agent.

Tracing turns on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (in the shell or
.env). Without them every function here is a no-op, so the agent behaves exactly as before and
nothing is sent anywhere. The local traces.jsonl file is written either way.

Each question becomes one trace. Each model call is a generation (with token usage), and each
tool call is a tool observation (with its input and output).
"""
from __future__ import annotations

import contextlib
import os
from typing import Any, Iterator

from sql_agent.config import load_env

load_env()


def _enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


class Tracer:
    """Wraps the Langfuse client. Methods are safe to call when tracing is off."""

    def __init__(self) -> None:
        self.enabled = _enabled() and os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() != "false"
        self._client: Any = None
        if self.enabled:
            from langfuse import Langfuse

            self._client = Langfuse()

    @contextlib.contextmanager
    def question(self, question: str, model: str) -> Iterator[Any]:
        """Root observation for one question. Yields the span (or None when off)."""
        if not self.enabled:
            yield None
            return
        with self._client.start_as_current_observation(
            name="sql-agent.question", as_type="agent", input={"question": question},
            metadata={"model": model},
        ) as span:
            yield span

    @contextlib.contextmanager
    def generation(self, model: str, input_messages: Any) -> Iterator[Any]:
        if not self.enabled:
            yield None
            return
        with self._client.start_as_current_observation(
            name="claude.messages.create", as_type="generation", model=model, input=input_messages,
        ) as gen:
            yield gen

    def record_generation(self, gen: Any, output: Any, input_tokens: int, output_tokens: int,
                          stop_reason: str) -> None:
        if gen is None:
            return
        gen.update(
            output=output,
            usage_details={"input": input_tokens, "output": output_tokens},
            metadata={"stop_reason": stop_reason},
        )

    @contextlib.contextmanager
    def tool(self, name: str, args: dict[str, Any]) -> Iterator[Any]:
        if not self.enabled:
            yield None
            return
        with self._client.start_as_current_observation(
            name=f"tool.{name}", as_type="tool", input=args,
        ) as span:
            yield span

    def record_tool(self, span: Any, output: str, is_error: bool) -> None:
        if span is None:
            return
        span.update(output=output[:4000], level="ERROR" if is_error else "DEFAULT")

    def finish(self, span: Any, answer: str, stop_reason: str, cost_usd: float | None) -> None:
        if span is None:
            return
        span.update(output={"answer": answer}, metadata={"stop_reason": stop_reason, "cost_usd": cost_usd})

    def score(self, name: str, value: float | str, comment: str | None = None) -> None:
        """Attach a score to the current trace (for example task success from the eval)."""
        if not self.enabled:
            return
        self._client.score_current_trace(name=name, value=value, comment=comment)

    def flush(self) -> None:
        if self.enabled and self._client is not None:
            self._client.flush()
