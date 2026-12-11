"""Read-only access to the Chinook SQLite database.

Safety is enforced in code, not in the prompt:
  * the file is opened with mode=ro and PRAGMA query_only=ON,
  * an SQLite authorizer allows only SELECT/READ/FUNCTION/RECURSIVE operations,
  * only one statement starting with SELECT or WITH is accepted,
  * results are capped and queries are aborted after a time limit.
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "Chinook_Sqlite.sqlite"
DEFAULT_MAX_ROWS = 100
DEFAULT_TIMEOUT_S = 5.0

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_LEADING_COMMENTS = re.compile(r"^(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)*", re.DOTALL)


class SQLError(Exception):
    """A problem with the query that should be shown to the model so it can retry."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool = False
    sql: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
        }
        if self.truncated:
            out["note"] = "Result truncated; add LIMIT/aggregation or a narrower filter."
        return out


def _authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _clean_value(v: Any) -> Any:
    if isinstance(v, (bytes, bytearray)):
        return f"<blob {len(v)} bytes>"
    return v


class Database:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_DB
        if not self.path.exists():
            raise FileNotFoundError(f"Database not found: {self.path}")

    # -- connections -----------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        uri = self.path.resolve().as_uri() + "?mode=ro"
        con = sqlite3.connect(uri, uri=True)
        con.execute("PRAGMA query_only = ON")
        return con

    # -- schema helpers (internal, no authorizer needed) ------------------------
    def table_names(self) -> list[str]:
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [r[0] for r in rows]
        finally:
            con.close()

    def list_tables(self) -> list[dict[str, Any]]:
        con = self._connect()
        try:
            out = []
            for name in self.table_names():
                n = con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                out.append({"table": name, "rows": n})
            return out
        finally:
            con.close()

    def describe_table(self, table: str) -> dict[str, Any]:
        names = self.table_names()
        match = next((n for n in names if n.lower() == str(table).strip().lower()), None)
        if match is None:
            raise SQLError(f"Unknown table {table!r}. Tables: {', '.join(names)}")
        con = self._connect()
        try:
            cols = [
                {"name": r[1], "type": r[2], "primary_key": bool(r[5])}
                for r in con.execute(f'PRAGMA table_info("{match}")')
            ]
            fks = [
                {"column": r[3], "references": f"{r[2]}.{r[4]}"}
                for r in con.execute(f'PRAGMA foreign_key_list("{match}")')
            ]
            cur = con.execute(f'SELECT * FROM "{match}" LIMIT 3')
            sample_cols = [d[0] for d in cur.description]
            sample = [[_clean_value(v) for v in row] for row in cur.fetchall()]
            return {
                "table": match,
                "columns": cols,
                "foreign_keys": fks,
                "sample_columns": sample_cols,
                "sample_rows": sample,
            }
        finally:
            con.close()

    # -- user SQL --------------------------------------------------------------
    def run_sql(
        self,
        query: str,
        max_rows: int = DEFAULT_MAX_ROWS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> QueryResult:
        if not isinstance(query, str) or not query.strip():
            raise SQLError("Empty query.")
        sql = query.strip().rstrip(";").strip()
        body = _LEADING_COMMENTS.sub("", sql, count=1)
        first = re.match(r"[A-Za-z]+", body)
        if not first or first.group(0).lower() not in {"select", "with"}:
            raise SQLError("Only a single read-only SELECT (or WITH ... SELECT) statement is allowed.")

        con = self._connect()
        try:
            con.set_authorizer(_authorizer)
            deadline = time.monotonic() + timeout_s
            con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
            cur = con.execute(sql)
            columns = [d[0] for d in cur.description] if cur.description else []
            fetched = cur.fetchmany(max_rows + 1)
        except (sqlite3.Error, sqlite3.Warning) as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                msg = f"Query exceeded the {timeout_s:.0f}s time limit. Simplify it or add filters."
            elif "not authorized" in msg.lower():
                msg = "Query uses an operation that is not allowed (read-only SELECT only)."
            raise SQLError(f"{type(exc).__name__}: {msg}") from exc
        finally:
            con.close()

        truncated = len(fetched) > max_rows
        rows = [[_clean_value(v) for v in row] for row in fetched[:max_rows]]
        return QueryResult(columns=columns, rows=rows, truncated=truncated, sql=sql)
