"""Run the eval with the agent calling its tools THROUGH the MCP server.

Usage (from the sql-agent folder, with PYTHONPATH set to it):
    python scripts/run_mcp_eval.py --set hard --sleep 15
    python scripts/run_mcp_eval.py --ids q01 q09 h03          # tiny smoke test
Grading and reference answers are identical to eval/run_eval.py.
"""
import argparse
import asyncio
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import anthropic

from eval.grading import grade_answer, grade_unanswerable
from eval.run_eval import load_questions, reference_rows, ROOT as EVAL_ROOT
from sql_agent.agent import DEFAULT_MODEL
from sql_agent.db import Database
from sql_agent.mcp_agent import MCPSQLAgent


async def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="base", choices=["base", "hard", "both"])
    p.add_argument("--ids", nargs="*")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium")
    p.add_argument("--sleep", type=float, default=15.0)
    args = p.parse_args()

    db = Database()
    questions = []
    if args.set in ("base", "both"):
        questions += load_questions(EVAL_ROOT / "questions.json")
    if args.set in ("hard", "both"):
        questions += load_questions(EVAL_ROOT / "questions_hard.json")
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    if args.limit:
        questions = questions[: args.limit]

    agent = MCPSQLAgent(model=args.model, effort=args.effort)
    rows, api_failed = [], []
    for i, q in enumerate(questions):
        if i and args.sleep:
            time.sleep(args.sleep)
        try:
            r = await agent.ask(q["question"])
        except anthropic.APIStatusError as e:
            api_failed.append(q["id"])
            print(f"ERROR {q['id']} {e.status_code} {type(e).__name__}")
            if isinstance(e, anthropic.RateLimitError):
                time.sleep(max(args.sleep, 60))
            continue
        if q.get("unanswerable"):
            ok, why = grade_unanswerable(r.answer, bool(r.queries))
            expected = "unanswerable"
        else:
            ref = reference_rows(db, q["reference_sql"])
            ok, why = grade_answer(r.answer, ref, q["key_cols"], q["rows"])
            expected = ref[: q["rows"]]
        ok = ok and r.completed
        rows.append({"id": q["id"], "category": q["category"], "question": q["question"], "passed": ok,
                     "why_failed": [] if ok else why, "expected": expected, "answer": r.answer,
                     "stop_reason": r.stop_reason, "tool_calls": r.tool_calls, "sql_errors": r.sql_errors,
                     "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "latency_s": r.latency_s})
        print(f"{'PASS' if ok else 'FAIL'} {q['id']} ({q['category']}) calls={r.tool_calls} err={r.sql_errors} "
              f"tokens={r.input_tokens}/{r.output_tokens} {r.latency_s}s")

    n = len(rows)
    if not n:
        print("No questions completed.")
        return 1
    by_cat = defaultdict(list)
    for x in rows:
        by_cat[x["category"]].append(x["passed"])
    summary = {
        "transport": "MCP (stdio subprocess per question)", "model": args.model, "effort": args.effort,
        "question_set": args.set, "questions": n, "api_errors_excluded": api_failed,
        "passed": sum(x["passed"] for x in rows), "task_success_rate": round(sum(x["passed"] for x in rows) / n, 3),
        "avg_tool_calls": round(sum(x["tool_calls"] for x in rows) / n, 2),
        "sql_errors_total": sum(x["sql_errors"] for x in rows),
        "avg_input_tokens": round(sum(x["input_tokens"] for x in rows) / n),
        "avg_output_tokens": round(sum(x["output_tokens"] for x in rows) / n),
        "median_latency_s": round(statistics.median(x["latency_s"] for x in rows), 2),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
    }
    out = EVAL_ROOT / "results"
    out.mkdir(exist_ok=True)
    path = out / f"mcp-results-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"summary": summary, "results": rows}, indent=2, default=str), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
