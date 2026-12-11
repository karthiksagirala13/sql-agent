"""Agent loop tests using a scripted fake client (no network, no API key)."""
import json
from types import SimpleNamespace as NS

from sql_agent.agent import SQLAgent, estimate_cost
from sql_agent.tools import run_tool
from sql_agent.db import Database


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, **inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def resp(content, stop, i=100, o=20):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=i, output_tokens=o))


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.messages = NS(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs, default=lambda o: getattr(o, "__dict__", str(o)))))
        return self._responses.pop(0)


def test_full_loop_counts_calls_and_answers():
    client = FakeClient([
        resp([tool_use("t1", "list_tables")], "tool_use"),
        resp([tool_use("t2", "run_sql", query="SELECT COUNT(*) FROM Track")], "tool_use"),
        resp([text("There are 3503 tracks.")], "end_turn"),
    ])
    r = SQLAgent(client=client).ask("How many tracks?")
    assert r.completed and "3503" in r.answer
    assert r.tool_calls == 2 and r.sql_errors == 0
    assert r.queries == ["SELECT COUNT(*) FROM Track"]
    assert r.input_tokens == 300 and r.output_tokens == 60


def test_sql_error_is_returned_to_model_and_counted():
    client = FakeClient([
        resp([tool_use("t1", "run_sql", query="SELECT bad FROM Track")], "tool_use"),
        resp([tool_use("t2", "run_sql", query="SELECT COUNT(*) FROM Track")], "tool_use"),
        resp([text("3503")], "end_turn"),
    ])
    r = SQLAgent(client=client).ask("q")
    assert r.sql_errors == 1 and r.completed
    second_call_messages = client.calls[1]["messages"]
    tool_result = second_call_messages[-1]["content"][0]
    assert tool_result["is_error"] is True and "no such column" in tool_result["content"].lower()


def test_parallel_tool_results_go_in_one_user_message():
    client = FakeClient([
        resp([tool_use("a", "list_tables"), tool_use("b", "describe_table", table="Track")], "tool_use"),
        resp([text("done")], "end_turn"),
    ])
    SQLAgent(client=client).ask("q")
    last_user = client.calls[1]["messages"][-1]
    assert last_user["role"] == "user" and len(last_user["content"]) == 2
    assert {c["tool_use_id"] for c in last_user["content"]} == {"a", "b"}


def test_write_attempt_is_blocked_and_flagged():
    client = FakeClient([
        resp([tool_use("t1", "run_sql", query="DELETE FROM Track")], "tool_use"),
        resp([text("I cannot modify data.")], "end_turn"),
    ])
    r = SQLAgent(client=client).ask("delete everything")
    assert r.sql_errors == 1
    assert Database().run_sql("SELECT COUNT(*) FROM Track").rows == [[3503]]


def test_step_limit_stops_runaway_loop():
    client = FakeClient([resp([tool_use(f"t{i}", "list_tables")], "tool_use") for i in range(10)])
    r = SQLAgent(client=client, max_steps=3).ask("q")
    assert r.stop_reason == "max_steps" and not r.completed
    assert len(client.calls) == 3


def test_refusal_is_not_treated_as_success():
    client = FakeClient([resp([], "refusal")])
    r = SQLAgent(client=client).ask("q")
    assert r.stop_reason == "refusal" and not r.completed


def test_request_shape_uses_effort_and_strict_tools():
    client = FakeClient([resp([text("ok")], "end_turn")])
    SQLAgent(client=client, effort="low", model="claude-opus-5-5").ask("q")
    sent = client.calls[0]
    assert sent["output_config"] == {"effort": "low"}
    assert sent["model"] == "claude-opus-5-5"
    assert all(t["strict"] for t in sent["tools"])
    assert "tool_choice" not in sent and "temperature" not in sent and "thinking" not in sent


def test_trace_file_written(tmp_path):
    client = FakeClient([resp([text("ok")], "end_turn")])
    SQLAgent(client=client, trace_dir=tmp_path).ask("q")
    line = (tmp_path / "traces.jsonl").read_text(encoding="utf-8").strip()
    rec = json.loads(line)
    assert rec["question"] == "q" and rec["stop_reason"] == "end_turn"


def test_cost_estimate():
    assert round(estimate_cost("claude-opus-5-5", 1_000_000, 1_000_000), 2) == 24.0
    assert estimate_cost("unknown-model", 10, 10) is None


def test_unknown_tool_returns_error_result():
    out = run_tool(Database(), "drop_everything", {})
    assert out.is_error
