"""Run the agent on eval/questions.json and report success rate, SQL errors, tool calls and cost.

Usage (from the sql-agent folder):
    python -m eval.run_eval --limit 3            # cheap smoke run
    python -m eval.run_eval                      # all questions
    python -m eval.run_eval --model claude-sonnet-5-5 --effort low
Reference answers are computed by running reference_sql against the database, not typed by hand.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from eval.grading import grade_answer, grade_unanswerable
from sql_agent.agent import DEFAULT_MODEL, SQLAgent
from sql_agent.db import Database

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "questions.json"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def reference_rows(db: Database, sql: str) -> list[list]:
    return db.run_sql(sql, max_rows=50).rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--set", default="base", choices=["base", "hard"],
                   help="base = questions.json (31), hard = questions_hard.json (22)")
    p.add_argument("--limit", type=int, default=0, help="Only run the first N questions")
    p.add_argument("--ids", nargs="*", help="Only run these question ids")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--sleep", type=float, default=20.0, help="Seconds to wait between questions (rate limits)")
    args = p.parse_args(argv)

    db = Database()
    questions = load_questions(ROOT / ("questions_hard.json" if args.set == "hard" else "questions.json"))
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    if args.limit:
        questions = questions[: args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    agent = SQLAgent(db=db, model=args.model, effort=args.effort, trace_dir=out_dir / f"traces-{stamp}")

    import anthropic

    rows_out: list[dict] = []
    partial = out_dir / f"results-{stamp}.partial.jsonl"
    for i, q in enumerate(questions):
        if i and args.sleep:
            time.sleep(args.sleep)
        try:
            r = agent.ask(q["question"])
        except anthropic.APIStatusError as e:
            # Record the failure and keep going; an API error is not the agent's mistake, so it
            # is reported separately and excluded from the success rate.
            row = {"id": q["id"], "category": q["category"], "question": q["question"],
                   "passed": False, "api_error": f"{e.status_code} {type(e).__name__}"}
            rows_out.append(row)
            with partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"ERROR {q['id']} ({q['category']}) {row['api_error']}")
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
        rows_out.append(
            {
                "id": q["id"], "category": q["category"], "question": q["question"],
                "passed": ok, "why_failed": why if not ok else [], "expected": expected,
                "answer": r.answer, "stop_reason": r.stop_reason, "tool_calls": r.tool_calls,
                "sql_errors": r.sql_errors, "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens, "cost_usd": r.cost_usd, "latency_s": r.latency_s,
            }
        )
        with partial.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rows_out[-1], default=str) + "\n")
        print(f"{'PASS' if ok else 'FAIL'} {q['id']} ({q['category']}) calls={r.tool_calls} err={r.sql_errors} "
              f"tokens={r.input_tokens}/{r.output_tokens}")

    api_failed = [x for x in rows_out if "api_error" in x]
    rows_out = [x for x in rows_out if "api_error" not in x]
    n = len(rows_out)
    if n == 0:
        print(f"No questions completed ({len(api_failed)} API errors).")
        return 1
    passed = sum(x["passed"] for x in rows_out)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for x in rows_out:
        by_cat[x["category"]].append(x["passed"])
    total_calls = sum(x["tool_calls"] for x in rows_out)
    total_err = sum(x["sql_errors"] for x in rows_out)
    summary = {
        "model": args.model, "effort": args.effort, "question_set": args.set, "questions": n,
        "api_errors_excluded": [x["id"] for x in api_failed],
        "task_success_rate": round(passed / n, 3), "passed": passed,
        "avg_tool_calls": round(total_calls / n, 2), "sql_errors_total": total_err,
        "sql_errors_per_question": round(total_err / n, 3),
        "avg_input_tokens": round(sum(x["input_tokens"] for x in rows_out) / n),
        "avg_output_tokens": round(sum(x["output_tokens"] for x in rows_out) / n),
        "avg_cost_usd": (None if any(x["cost_usd"] is None for x in rows_out)
                         else round(sum(x["cost_usd"] for x in rows_out) / n, 5)),
        "median_latency_s": round(statistics.median(x["latency_s"] for x in rows_out), 2),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
        "note": "n is small; one question moves success rate by about 3 points.",
    }
    (out_dir / f"results-{stamp}.json").write_text(
        json.dumps({"summary": summary, "results": rows_out}, indent=2, default=str), encoding="utf-8"
    )
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
