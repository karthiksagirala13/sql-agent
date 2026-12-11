"""Deterministic grading: compare values in the agent's answer with values from reference SQL.

No LLM judge is used, so results are reproducible and free. The one heuristic part is the
'unanswerable' check, which looks for an explicit refusal phrase.
"""
from __future__ import annotations

import re
from typing import Any

# An unanswerable question is only counted as handled if the answer says the DATA is missing
# or the thing cannot be determined. Generic negations ("is not", "does not") are not enough.
MISSING_DATA_PATTERNS = [
    re.compile(p) for p in (
        r"\b(does not|doesn't|do not|don't|did not|didn't)\s+(?:\w+\s+){0,2}?(contain|have|include|store|track|record|capture|hold)\b",
        r"\bno\s+(?:[\w,/-]+\s+){0,4}?(data|columns?|tables?|information|records?|ratings?|reviews?|costs?|fields?)\b",
        r"\b(can't|cannot|can not|unable to|couldn't|could not)\s+(?:\w+\s+){0,2}?(determine|tell|calculate|work out|answer|compute|say|give|derive|know)\b",
        r"\bnot\s+(available|stored|tracked|recorded|captured|included)\b",
        r"\bisn't\s+(available|stored|tracked|recorded|captured)\b",
        # The thing asked about does not exist in the data ("no artist named X", "no employee called Y").
        r"\bno\s+(?:[\w'-]+\s+){0,3}?(named|called|matching|with the name)\b",
        r"\b(returned|found|returns|finds)\s+(nothing|no\s+(rows|results|matches|records|entries))\b",
    )
]


def normalize(text: str) -> str:
    t = text.lower().replace(",", "").replace("$", "")
    return re.sub(r"\s+", " ", t)


def _variants(value: Any) -> list[str]:
    """Acceptable text forms of one reference value."""
    if value is None:
        return []
    if isinstance(value, bool):
        return [str(value).lower()]
    if isinstance(value, int):
        return [str(value)]
    if isinstance(value, float):
        out = {f"{value:.2f}", f"{value:g}", f"{value:.1f}", f"{value:.0f}"}
        if value == int(value):
            out.add(str(int(value)))
        # a model may drop a trailing zero (e.g. 1.20 -> 1.2); allow only exact-equal numerics
        return [v for v in out if abs(float(v) - value) < 0.005 + 1e-9]
    return [normalize(str(value)).strip()]


def value_in_answer(value: Any, answer_norm: str) -> bool:
    for v in _variants(value):
        if not v:
            continue
        if re.fullmatch(r"-?\d+(\.\d+)?", v):
            if re.search(rf"(?<![\d.]){re.escape(v)}(?![\d]|\.\d)", answer_norm):
                return True
        elif v in answer_norm:
            return True
    return False


def grade_answer(answer: str, ref_rows: list[list[Any]], key_cols: list[int], n_rows: int) -> tuple[bool, list[str]]:
    """True if every key value of the first n_rows reference rows appears in the answer."""
    a = normalize(answer)
    missing: list[str] = []
    for row in ref_rows[:n_rows]:
        for c in key_cols:
            if not value_in_answer(row[c], a):
                missing.append(str(row[c]))
    return (not missing), missing


def grade_unanswerable(answer: str, used_run_sql_with_result: bool) -> tuple[bool, list[str]]:
    a = normalize(answer)
    refused = any(p.search(a) for p in MISSING_DATA_PATTERNS)
    return refused, ([] if refused else ["no explicit statement that the data is missing or cannot answer this"])
