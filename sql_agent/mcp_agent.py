"""The same agent loop as agent.py, but every tool call goes through the MCP server.

The agent starts `python -m sql_agent.mcp_server` as a subprocess (stdio), asks it for the
tool list, passes those tools to Claude, and sends each tool_use to the server with
session.call_tool. Nothing here imports tools.py for execution, so this tests the real MCP path.
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from sql_agent.agent import SYSTEM_PROMPT, AgentResult, DEFAULT_MODEL, estimate_cost
from sql_agent.config import load_env

ROOT = Path(__file__).resolve().parent.parent


def _mcp_tool_to_anthropic(t: Any) -> dict[str, Any]:
    """Convert an MCP tool listing to the Messages API tool shape.

    strict=True requires additionalProperties=false on the schema. MCP's generated schemas omit
    it, and the gateway rejects them, so set it here. Same arguments as tools.py.
    """
    schema = dict(t.input_schema)
    schema.setdefault("additionalProperties", False)
    return {
        "name": t.name,
        "description": t.description or "",
        "input_schema": schema,
        "strict": True,
    }


class MCPSQLAgent:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", max_steps: int = 8,
                 max_tokens: int = 16000, client: Any | None = None, max_retries: int = 6) -> None:
        load_env()
        self.model = model
        self.effort = effort
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self._client = client
        self.max_retries = max_retries

    def _anthropic(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(max_retries=self.max_retries)
        return self._client

    async def ask(self, question: str) -> AgentResult:
        import uuid

        run_id = uuid.uuid4().hex[:12]
        started = time.monotonic()
        result = AgentResult(question=question, answer="", stop_reason="", model=self.model, run_id=run_id)
        params = StdioServerParameters(command=sys.executable, args=["-m", "sql_agent.mcp_server"], cwd=str(ROOT))

        async with AsyncExitStack() as stack:
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listing = await session.list_tools()
            tools = [_mcp_tool_to_anthropic(t) for t in listing.tools]
            messages: list[dict[str, Any]] = [{"role": "user", "content": question}]

            for step in range(1, self.max_steps + 1):
                response = self._anthropic().messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=SYSTEM_PROMPT,
                    tools=tools,
                    messages=messages,
                    output_config={"effort": self.effort},
                )
                usage = response.usage
                result.input_tokens += usage.input_tokens + (getattr(usage, "cache_read_input_tokens", 0) or 0) + (
                    getattr(usage, "cache_creation_input_tokens", 0) or 0)
                result.output_tokens += usage.output_tokens
                result.stop_reason = response.stop_reason

                text = "".join(b.text for b in response.content if b.type == "text")
                tool_uses = [b for b in response.content if b.type == "tool_use"]
                result.steps.append({"step": step, "stop_reason": response.stop_reason, "text": text,
                                     "tool_calls": [{"name": t.name, "input": t.input} for t in tool_uses]})

                if response.stop_reason == "refusal" or response.stop_reason != "tool_use" or not tool_uses:
                    result.answer = text
                    break

                messages.append({"role": "assistant", "content": response.content})
                tool_results = []
                for tu in tool_uses:
                    result.tool_calls += 1
                    if tu.name == "run_sql":
                        result.queries.append(str(tu.input.get("query", "")))
                    call = await session.call_tool(tu.name, dict(tu.input))
                    content = "".join(getattr(c, "text", "") for c in call.content)
                    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tu.id, "content": content}
                    if call.is_error:
                        block["is_error"] = True
                        if tu.name == "run_sql":
                            result.sql_errors += 1
                    elif tu.name == "run_sql":
                        try:
                            data = json.loads(content)
                            from sql_agent.db import QueryResult
                            result.last_query = QueryResult(columns=data["columns"], rows=data["rows"],
                                                            truncated=data["truncated"])
                        except (ValueError, KeyError):
                            pass
                    tool_results.append(block)
                    result.steps[-1].setdefault("tool_results", []).append(
                        {"name": tu.name, "is_error": bool(call.is_error), "preview": content[:300]})
                messages.append({"role": "user", "content": tool_results})
            else:
                result.stop_reason = "max_steps"

        result.latency_s = round(time.monotonic() - started, 2)
        cost = estimate_cost(self.model, result.input_tokens, result.output_tokens)
        result.cost_usd = round(cost, 6) if cost is not None else None
        return result
