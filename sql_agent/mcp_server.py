"""Expose the read-only database tools over MCP (stdio) so any MCP client or agent can use them.

Run:  python -m sql_agent.mcp_server
"""
from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer

from sql_agent.db import Database
from sql_agent.tools import run_tool

mcp = MCPServer("chinook-sql", instructions="Read-only SQL access to the Chinook music-store SQLite database.")
_db = Database()


def _call(name: str, args: dict) -> str:
    out = run_tool(_db, name, args)
    return out.content if not out.is_error else json.dumps({"error": out.content})


@mcp.tool()
def list_tables() -> str:
    """List every table in the database with its row count."""
    return _call("list_tables", {})


@mcp.tool()
def describe_table(table: str) -> str:
    """Show a table's columns, keys and 3 sample rows."""
    return _call("describe_table", {"table": table})


@mcp.tool()
def run_sql(query: str) -> str:
    """Run one read-only SQLite SELECT query and return up to 100 rows."""
    return _call("run_sql", {"query": query})


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
