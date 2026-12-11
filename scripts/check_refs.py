"""Print every reference answer for the eval files, and flag ties at the cutoff for ranked questions.

Usage: python scripts/check_refs.py [questions.json | questions_hard.json ...]
"""
import json
import re
import sys
from pathlib import Path

from sql_agent.db import Database

EVAL = Path(__file__).resolve().parent.parent / "eval"
files = [Path(a) for a in sys.argv[1:]] or [EVAL / "questions.json", EVAL / "questions_hard.json"]
db = Database()
for f in files:
    print(f"== {f.name}")
    for q in json.loads(f.read_text(encoding="utf-8")):
        if q.get("unanswerable"):
            print(f'{q["id"]}: (unanswerable)')
            continue
        sql = q["reference_sql"]
        rows = db.run_sql(sql, max_rows=50).rows
        flag = ""
        if len(rows) != q["rows"] and "LIMIT" not in sql.upper().split(")")[-1]:
            flag += f"   <-- expected {q['rows']} rows, got {len(rows)}"
        m = re.search(r"LIMIT\s+(\d+)\s*$", sql, re.I)
        if m:
            n = int(m.group(1))
            wider = re.sub(r"LIMIT\s+\d+\s*$", f"LIMIT {n + 1}", sql, flags=re.I)
            w = db.run_sql(wider, max_rows=50).rows
            if len(w) > n and w[n - 1][q["key_cols"][-1]] == w[n][q["key_cols"][-1]]:
                flag += "   <-- TIE at cutoff"
        print(f'{q["id"]}: {rows[: max(q["rows"], 1)]}{flag}')
