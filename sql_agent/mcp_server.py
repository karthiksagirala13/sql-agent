"""Expose the read-only database tools over MCP (stdio) so any MCP client can use them.

Run:  python -m sql_agent.mcp_server

Tool descriptions are taken from tools.py, so an MCP client sees the same guidance the
built-in agent sees. Expected failures (bad SQL, unknown table) raise ToolError, so the client
receives the real message with isError=True instead of a generic "Error executing tool".
"""
from __future__ import annotations

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from sql_agent.db import Database
from sql_agent.tools import TOOLS, run_tool

mcp = MCPServer("chinook-sql", instructions="Read-only SQL access to the Chinook music-store SQLite database.")
_db = Database()


def _desc(name: str) -> str:
    return next(t["description"] for t in TOOLS if t["name"] == name)


def _call(name: str, args: dict) -> str:
    out = run_tool(_db, name, args)
    if out.is_error:
        raise ToolError(out.content)
    return out.content


@mcp.tool(description=_desc("list_tables"))
def list_tables() -> str:
    return _call("list_tables", {})


@mcp.tool(description=_desc("describe_table"))
def describe_table(table: Annotated[str, Field(description="Table name, e.g. Invoice")]) -> str:
    return _call("describe_table", {"table": table})


@mcp.tool(description=_desc("run_sql"))
def run_sql(query: Annotated[str, Field(description="A single SQLite SELECT statement")]) -> str:
    return _call("run_sql", {"query": query})


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
