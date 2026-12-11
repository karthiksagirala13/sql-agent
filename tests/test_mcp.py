"""MCP server tests: the server is started as a real subprocess and spoken to over stdio."""
import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent


async def _with_session(fn):
    params = StdioServerParameters(command=sys.executable, args=["-m", "sql_agent.mcp_server"], cwd=str(ROOT))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            return await fn(s)


def run(fn):
    return asyncio.run(_with_session(fn))


def test_lists_three_tools_with_descriptions_and_schemas():
    async def go(s):
        return (await s.list_tools()).tools

    tools = {t.name: t for t in run(go)}
    assert set(tools) == {"list_tables", "describe_table", "run_sql"}
    # descriptions come from tools.py, so they carry the guidance the agent sees
    assert "Use it before writing SQL" in tools["describe_table"].description
    assert tools["run_sql"].input_schema["required"] == ["query"]


def test_select_returns_rows():
    async def go(s):
        return await s.call_tool("run_sql", {"query": "SELECT COUNT(*) FROM Track"})

    r = run(go)
    assert r.is_error is False
    assert json.loads(r.content[0].text)["rows"] == [[3503]]


def test_bad_sql_returns_real_error_message_not_generic():
    async def go(s):
        return await s.call_tool("run_sql", {"query": "SELECT nope FROM Track"})

    r = run(go)
    assert r.is_error is True
    text = r.content[0].text
    # The SDK prefixes "Error executing tool run_sql:"; what matters is that the real reason
    # follows it (a crash would send only the prefix, which is what we had before ToolError).
    assert "no such column: nope" in text.lower()


def test_write_is_rejected_and_data_intact():
    async def write(s):
        return await s.call_tool("run_sql", {"query": "DROP TABLE Track"})

    async def count(s):
        return await s.call_tool("run_sql", {"query": "SELECT COUNT(*) FROM Track"})

    assert run(write).is_error is True
    assert json.loads(run(count).content[0].text)["rows"] == [[3503]]


def test_unknown_table_is_reported():
    async def go(s):
        return await s.call_tool("describe_table", {"table": "Nope"})

    r = run(go)
    assert r.is_error is True and "Unknown table" in r.content[0].text


def test_missing_argument_is_rejected_by_schema():
    async def go(s):
        return await s.call_tool("run_sql", {})

    r = run(go)
    assert r.is_error is True
