"""A tool-using SQL analyst agent built on the Anthropic Messages API (manual loop).

A manual loop (not the SDK tool runner) is used on purpose: every step is traced,
tool calls are counted, and a hard step limit is enforced.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sql_agent.db import Database, QueryResult
from sql_agent.config import load_env
from sql_agent.tools import TOOLS, run_tool

load_env()
# Precedence: SQL_AGENT_MODEL, then ANTHROPIC_MODEL from .env, then the default.
DEFAULT_MODEL = os.environ.get("SQL_AGENT_MODEL") or os.environ.get("ANTHROPIC_MODEL") or "claude-opus-5-5"

# USD per 1M tokens (input, output). Source: Anthropic model pricing table, cached 2026-11-03.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

SYSTEM_PROMPT = """You are a careful data analyst answering questions about the Chinook music-store database (SQLite).

How to work:
- Inspect the schema with list_tables and describe_table before writing SQL. Do not guess column names.
- Write SQLite SQL and run it with run_sql. If a query errors or looks wrong, fix it and try again.
- Check that the result actually answers the question (right grain, right filters, no double counting) before answering.
- Answer only from query results. If the data cannot answer the question, say so plainly instead of guessing.

Facts about this copy of the data:
- Invoice dates run from 2021-01-01 to 2025-12-22, stored as text like '2023-05-14 00:00:00'. Use strftime('%Y', InvoiceDate) for years.
- Revenue is SUM(InvoiceLine.UnitPrice * InvoiceLine.Quantity), or SUM(Invoice.Total) at invoice level.
- Track.GenreId, Track.AlbumId and Album.ArtistId link tracks to genres, albums and artists.

Final answer format: reply in 1-3 sentences. State the key numbers and names exactly as returned by the database. Do not include SQL in the final answer."""


@dataclass
class AgentResult:
    question: str
    answer: str
    stop_reason: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: int = 0
    sql_errors: int = 0
    queries: list[str] = field(default_factory=list)
    last_query: QueryResult | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_s: float = 0.0
    model: str = ""
    run_id: str = ""

    @property
    def completed(self) -> bool:
        return self.stop_reason == "end_turn" and bool(self.answer.strip())


def _total_input(usage: Any) -> int:
    """All input tokens for one call: uncached + cache reads + cache writes."""
    return (
        (getattr(usage, "input_tokens", 0) or 0)
        + (getattr(usage, "cache_read_input_tokens", 0) or 0)
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
    )


def _blocks_for_trace(content: Any) -> list[dict[str, Any]]:
    """Plain-dict view of response blocks for tracing. Thinking text is never recorded."""
    out: list[dict[str, Any]] = []
    for b in content:
        if getattr(b, "type", None) == "thinking":
            continue
        if getattr(b, "type", None) == "text":
            out.append({"type": "text", "text": b.text})
        elif getattr(b, "type", None) == "tool_use":
            out.append({"type": "tool_use", "name": b.name, "input": b.input})
        else:
            out.append({"type": getattr(b, "type", "unknown")})
    return out


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD estimate, or None when the model's price is unknown (e.g. a gateway alias)."""
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


class SQLAgent:
    def __init__(
        self,
        db: Database | None = None,
        client: Any | None = None,
        model: str = DEFAULT_MODEL,
        max_steps: int = 8,
        effort: str = "medium",
        trace_dir: str | Path | None = None,
        max_tokens: int = 16000,
        max_retries: int = 6,
    ) -> None:
        self.max_retries = max_retries
        self.db = db or Database()
        self._client = client
        self.model = model
        self.max_steps = max_steps
        self.effort = effort
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.max_tokens = max_tokens

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic  # imported lazily so tests and --help work without credentials

            # The SDK retries 429/5xx with exponential backoff and honours retry-after.
            self._client = anthropic.Anthropic(max_retries=self.max_retries)
        return self._client

    def ask(self, question: str) -> AgentResult:
        run_id = uuid.uuid4().hex[:12]
        started = time.monotonic()
        result = AgentResult(question=question, answer="", stop_reason="", model=self.model, run_id=run_id)
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        tracer = self._tracer()

        with tracer.question(question, self.model) as root:
            for step in range(1, self.max_steps + 1):
                with tracer.generation(self.model, messages) as gen:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=self.max_tokens,
                        system=SYSTEM_PROMPT,
                        tools=TOOLS,
                        messages=messages,
                        output_config={"effort": self.effort},
                    )
                    usage = response.usage
                    if gen is not None:  # only build the payload when tracing is on
                        tracer.record_generation(
                            gen,
                            output=_blocks_for_trace(response.content),
                            input_tokens=_total_input(usage),
                            output_tokens=usage.output_tokens,
                            stop_reason=response.stop_reason,
                        )
                result.input_tokens += _total_input(usage)
                result.output_tokens += usage.output_tokens
                result.stop_reason = response.stop_reason

                text = "".join(b.text for b in response.content if b.type == "text")
                tool_uses = [b for b in response.content if b.type == "tool_use"]
                result.steps.append(
                    {
                        "step": step,
                        "stop_reason": response.stop_reason,
                        "text": text,
                        "tool_calls": [{"name": t.name, "input": t.input} for t in tool_uses],
                    }
                )

                if response.stop_reason == "refusal":
                    result.answer = text
                    break
                if response.stop_reason != "tool_use" or not tool_uses:
                    result.answer = text
                    break

                # Keep the assistant turn unchanged (including any thinking blocks) and answer
                # every tool call in ONE user message.
                messages.append({"role": "assistant", "content": response.content})
                tool_results = []
                for tu in tool_uses:
                    with tracer.tool(tu.name, dict(tu.input)) as tspan:
                        out = run_tool(self.db, tu.name, dict(tu.input))
                        tracer.record_tool(tspan, out.content, out.is_error)
                    result.tool_calls += 1
                    if tu.name == "run_sql":
                        result.queries.append(str(tu.input.get("query", "")))
                        if out.is_error:
                            result.sql_errors += 1
                        elif out.query is not None:
                            result.last_query = out.query
                    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tu.id, "content": out.content}
                    if out.is_error:
                        block["is_error"] = True
                    tool_results.append(block)
                    result.steps[-1].setdefault("tool_results", []).append(
                        {"name": tu.name, "is_error": out.is_error, "preview": out.content[:300]}
                    )
                messages.append({"role": "user", "content": tool_results})
            else:
                result.stop_reason = "max_steps"

            result.latency_s = round(time.monotonic() - started, 2)
            cost = estimate_cost(self.model, result.input_tokens, result.output_tokens)
            result.cost_usd = round(cost, 6) if cost is not None else None
            tracer.finish(root, result.answer, result.stop_reason, result.cost_usd)
        tracer.flush()
        self._write_trace(result)
        return result

    def _tracer(self) -> Any:
        from sql_agent.tracing import Tracer

        if not hasattr(self, "_trace_obj"):
            self._trace_obj = Tracer()
        return self._trace_obj

    def _write_trace(self, r: AgentResult) -> None:
        if not self.trace_dir:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": r.run_id,
            "model": r.model,
            "question": r.question,
            "answer": r.answer,
            "stop_reason": r.stop_reason,
            "tool_calls": r.tool_calls,
            "sql_errors": r.sql_errors,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "cost_usd": r.cost_usd,
            "latency_s": r.latency_s,
            "steps": r.steps,
        }
        with (self.trace_dir / "traces.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
