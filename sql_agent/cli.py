"""Command line: python -m sql_agent.cli "your question" """
from __future__ import annotations

import argparse
import sys

from sql_agent.agent import DEFAULT_MODEL, SQLAgent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ask a question about the Chinook database.")
    p.add_argument("question", nargs="+", help="Question in plain English")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--trace-dir", default="traces", help="Where to write traces.jsonl (empty to disable)")
    p.add_argument("--show-sql", action="store_true", help="Print every SQL query the agent ran")
    args = p.parse_args(argv)

    agent = SQLAgent(model=args.model, effort=args.effort, trace_dir=args.trace_dir or None)
    r = agent.ask(" ".join(args.question))
    if args.show_sql:
        for i, q in enumerate(r.queries, 1):
            print(f"-- query {i}\n{q}\n")
    print(r.answer)
    print(
        f"\n[{r.stop_reason}] tool calls: {r.tool_calls}, SQL errors: {r.sql_errors}, "
        f"tokens in/out: {r.input_tokens}/{r.output_tokens}, "
        f"cost: {'n/a' if r.cost_usd is None else f'${r.cost_usd:.4f}'}, {r.latency_s}s",
        file=sys.stderr,
    )
    return 0 if r.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
