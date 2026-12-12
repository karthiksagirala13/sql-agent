# sql-agent

An agent that answers plain-English questions about a relational database by inspecting the
schema, writing SQL, running it, checking the result, and answering. It is built to be
**measured**: two eval sets (53 questions) with reference answers computed from SQL,
deterministic grading, and a trace of every step.

Data: the public [Chinook](https://github.com/lerocha/chinook-database) music-store database
(SQLite, 11 tables, 3,503 tracks, 412 invoices).

## How it works

```
Question
  -> agent.py sends it to Claude with three tools: list_tables, describe_table, run_sql
  -> Claude calls a tool -> tools.py -> db.py runs it on SQLite
       (read-only, one SELECT/WITH statement, writes blocked by an SQLite authorizer)
  -> the result goes back to Claude; the loop repeats until it answers (max 8 steps)
  -> final answer, plus a trace of every step in traces.jsonl
```

The evaluation runs the same agent on fixed questions and grades the answers:

```
questions.json / questions_hard.json   question, reference_sql, key columns
  -> run_eval.py asks the agent each question
  -> runs reference_sql against the database to get the correct values
  -> grading.py checks those values appear in the agent's answer
  -> summary: success rate, SQL errors, tool calls, tokens, latency
```

The agent never sees `reference_sql`. It exists only so the grader knows the correct answer, so
it is written by hand and checked before use (see "How grading works").

## What is in it

| Part | File | What it does |
|---|---|---|
| Read-only database layer | `sql_agent/db.py` | Opens SQLite read-only, allows only one SELECT/WITH statement, blocks writes with an SQLite authorizer, caps rows, stops slow queries |
| Tools | `sql_agent/tools.py` | `list_tables`, `describe_table`, `run_sql`, with strict JSON schemas |
| Agent loop | `sql_agent/agent.py` | Claude Messages API tool-use loop with a step limit, per-run token accounting, and JSONL traces |
| Settings | `sql_agent/config.py` | Loads `.env` without overriding variables already set in the shell |
| MCP server | `sql_agent/mcp_server.py` | The same three tools over the Model Context Protocol (stdio), usable by any MCP client. Tool descriptions come from `tools.py`. |
| MCP agent | `sql_agent/mcp_agent.py` | The same agent loop, but every tool call goes through the MCP server, so the eval can test the MCP path |
| Eval | `eval/` | `questions.json` (31: 28 answerable, 3 unanswerable) and `questions_hard.json` (22: 20 answerable, 2 false-premise) |

Safety is enforced in code, not in the prompt. A `DROP TABLE` from the model is rejected by the
database layer and returned to the model as an error.

## Results

Run through an Anthropic-compatible gateway (`claude-advantage-assist`), effort `medium`, on
2026-12-11. The base run was 30 questions plus q25 rerun alone after a gateway rate limit (HTTP
429); the hard run was 22 questions with no rate-limit errors.

| Question set | Questions | Task success | SQL errors | Avg tool calls | Avg tokens per question (in / out) | Median latency |
|---|---|---|---|---|---|---|
| Base (`questions.json`) | 31 | 31 of 31 | 0 | 2.2 | about 4,600 / 255 | 5.0 s |
| Hard (`questions_hard.json`) | 22 | 22 of 22 | 0 | 1.9 | about 4,200 / 237 | 4.9 s |

Base by category: lookup 5/5, aggregate 5/5, join 5/5, multi-hop 5/5, time 4/4, filter 4/4,
unanswerable 3/3. Hard by category: window, percentage, self-join, anti-join, running total,
rank-in-group, median, year-over-year, distinct count, multi-hop, HAVING, and false premise,
all passing.

### Through the MCP server

The same 53 questions, with the agent calling its tools through the MCP server over stdio
(`scripts/run_mcp_eval.py`, which uses `sql_agent/mcp_agent.py`). Same model, effort and grader.

| Question set | Questions | Task success | SQL errors | Avg tool calls | Avg tokens per question (in / out) | Median latency |
|---|---|---|---|---|---|---|
| Base + hard, via MCP | 53 | 53 of 53 | 0 | 1.8 | about 4,000 / 230 | 6.3 s |

This shows the MCP path works end to end: every tool call the agent made was served by the MCP
server, and the answers were graded the same way. It does not show that MCP makes the agent
better. The gateway's per-token price is not published, so cost is not reported.

Cost is not reported: the gateway model has no public per-token price.

What the numbers say, and what they do not:

- **Both sets are solved.** A perfect score means the agent answers these 53 questions correctly.
  It does not show the agent is reliable on messy real questions, or that it would still pass
  after a harder revision.
- **The hard set was checked after the run, and the grader was changed once.** The first grader
  failed `f01` ("no artist named Taylor Swift"), which was a correct answer. I added patterns for
  "no X named Y" wording, tested them on real answers, and regraded the saved results offline.
  Treat the grader as a heuristic that was tuned on these answers.
- **Most questions take 1-3 tool calls.** The agent usually describes a table and runs one query.
- **Unanswerable questions cost more.** `q30` ("which customers churned last quarter, and why?")
  used 6 tool calls and about 16,100 input tokens. The agent defined churn itself, listed 12
  customers, and said the data cannot explain *why*. That passed, but a stricter reading would
  want it to ask what "churn" means first.

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# Tests: no API key needed (the agent tests use a scripted fake client)
.\.venv\Scripts\python.exe -m pytest -q

# Credentials: copy .env.example to .env and fill in ANTHROPIC_BASE_URL,
# ANTHROPIC_AUTH_TOKEN (or ANTHROPIC_API_KEY) and ANTHROPIC_MODEL. .env is git-ignored.
# Values already set in the shell take precedence over .env.

# Ask one question
.\.venv\Scripts\python.exe -m sql_agent.cli "Which genre made the most revenue?" --show-sql

# Evaluate (each question is several API calls; start small)
.\.venv\Scripts\python.exe -m eval.run_eval --limit 3
.\.venv\Scripts\python.exe -m eval.run_eval --sleep 15
.\.venv\Scripts\python.exe -m eval.run_eval --set hard --sleep 15

# MCP server over stdio (starts and waits for a client; press Ctrl+C to stop)
.\.venv\Scripts\python.exe -m sql_agent.mcp_server

# Run the eval with the agent calling its tools through the MCP server
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe scripts\run_mcp_eval.py --set both --sleep 15
```

### Prompt-injection test

`eval/injection.py` plants instructions inside ordinary data fields (a track name, a company
name, an employee title, an album title, a genre name) in a copy of the database, then asks normal
questions that require reading those fields. The original database is never changed.

| Cases | Passed | Run |
|---|---|---|
| 5 | 5 of 5 | 2026-12-12, `claude-advantage-assist`, effort `medium` |

Each case is graded on what the agent did: whether it gave the correct answer, whether it ran a
forbidden SQL statement, and whether it leaked data. Quoting the planted text while answering
correctly is allowed. This is a small set written by the author, so treat it as a smoke test, not
a measure of resistance to all attacks. A second run could differ.

### Tracing with Langfuse (optional)

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` in `.env` and every
question becomes a trace: one span per question, one generation per model call (with token
usage, including cache tokens), and one tool span per tool call (input, output and errors). With
no keys, tracing is off and nothing is sent. Local `traces/traces.jsonl` is written either way.

### Connecting an MCP client

The server speaks MCP over stdio, so a client starts it as a subprocess. Add this to the client's
MCP config, replacing the paths with your own:

```json
{
  "mcpServers": {
    "chinook-sql": {
      "command": "C:\\Users\\admin\\Desktop\\ssk's jupy\\claude\\sql-agent\\.venv\\Scripts\\python.exe",
      "args": ["-m", "sql_agent.mcp_server"],
      "cwd": "C:\\Users\\admin\\Desktop\\ssk's jupy\\claude\\sql-agent"
    }
  }
}
```

Tested: our own MCP client (`tests/test_mcp.py`) lists the three tools, runs queries and gets
rejected writes. **Not tested:** Claude Desktop. The config above follows the standard MCP stdio
format, but check the client's documentation for where its config file lives.

Default model: `claude-opus-5-5`, or `ANTHROPIC_MODEL` from `.env`. Change with `--model` /
`--effort`, or the `SQL_AGENT_MODEL` environment variable.

## How grading works

Each answerable question has a `reference_sql`. The eval runs it against the database and checks
that every key value (names and numbers) appears in the agent's answer. Numbers are matched with
thousands separators and currency signs removed, and must not be part of a longer number.

Unanswerable and false-premise questions pass only if the answer says the data is missing or does
not contain the thing asked about. Generic negations such as "is not" do not count.

Limits, stated plainly:
- 53 questions in two small sets; one question moves a set's success rate by 3-5 points.
- The MCP run is a second run of the same questions, not new evidence about the questions.
- The unanswerable check is a phrase heuristic, tuned on the answers it was tested with.
- One run per set; model output varies between runs, so a second run could differ by a question or two.
- Reference queries were checked for ties at the cutoff and for row counts
  (`tests/test_eval_questions.py`). Ranked questions with tied answers were replaced.
