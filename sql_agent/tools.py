"""Tool definitions shared by the agent loop and the MCP server."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sql_agent.db import Database, QueryResult, SQLError

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_tables",
        "description": "List every table in the database with its row count. Call this first to see what data exists.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "describe_table",
        "description": (
            "Show a table's columns and types, primary key, foreign keys, and 3 sample rows. "
            "Use it before writing SQL so you do not guess column names."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"table": {"type": "string", "description": "Table name, e.g. Invoice"}},
            "required": ["table"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_sql",
        "description": (
            "Run one read-only SQLite SELECT (or WITH ... SELECT) query and return up to 100 rows. "
            "Writes, PRAGMA, ATTACH and multiple statements are rejected."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A single SQLite SELECT statement"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


@dataclass
class ToolOutput:
    content: str
    is_error: bool = False
    query: QueryResult | None = None  # set for successful run_sql calls


def _dump(obj: Any) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


def run_tool(db: Database, name: str, args: dict[str, Any]) -> ToolOutput:
    """Execute one tool call. Never raises for bad input; returns an error result instead."""
    try:
        if name == "list_tables":
            return ToolOutput(_dump(db.list_tables()))
        if name == "describe_table":
            return ToolOutput(_dump(db.describe_table(args.get("table", ""))))
        if name == "run_sql":
            result = db.run_sql(args.get("query", ""))
            return ToolOutput(_dump(result.to_dict()), query=result)
        return ToolOutput(f"Unknown tool {name!r}.", is_error=True)
    except SQLError as exc:
        return ToolOutput(f"Error: {exc}", is_error=True)
