"""Regrade a saved results file offline with the current grader (no API calls)."""
import json
import sys
from pathlib import Path

from eval.grading import grade_unanswerable

path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
for r in data["results"]:
    if r["expected"] == "unanswerable":
        ok, why = grade_unanswerable(r["answer"], True)
        print(r["id"], "PASS" if ok else "FAIL", "(was", "PASS)" if r["passed"] else "FAIL)", why)
