"""Tracing tests. Langfuse is replaced by a fake that records observations; nothing is sent anywhere."""
import contextlib
from types import SimpleNamespace as NS

from sql_agent.agent import SQLAgent
from sql_agent import tracing


class FakeObs:
    def __init__(self, store, kind, name, kwargs):
        self.store, self.kind, self.name, self.kwargs, self.updates = store, kind, name, kwargs, []
        store.append(self)

    def update(self, **kw):
        self.updates.append(kw)


class FakeLangfuse:
    def __init__(self):
        self.observations = []
        self.flushed = 0

    @contextlib.contextmanager
    def start_as_current_observation(self, *, name, as_type="span", **kwargs):
        yield FakeObs(self.observations, as_type, name, kwargs)

    def flush(self):
        self.flushed += 1

    def score_current_trace(self, **kw):
        self.observations.append(("score", kw))


def make_tracer(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    t = tracing.Tracer.__new__(tracing.Tracer)
    t.enabled = True
    t._client = FakeLangfuse()
    return t


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, **inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def resp(content, stop, i=100, o=20):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=i, output_tokens=o))


class FakeClient:
    def __init__(self, responses):
        self._r = list(responses)
        self.messages = NS(create=lambda **kw: self._r.pop(0))


def test_disabled_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    t = tracing.Tracer()
    assert t.enabled is False
    with t.question("q", "m") as span:
        assert span is None
    t.flush()  # must not raise


def test_agent_creates_trace_generations_and_tool_spans(monkeypatch):
    tracer = make_tracer(monkeypatch)
    client = FakeClient([
        resp([tool_use("t1", "run_sql", query="SELECT COUNT(*) FROM Track")], "tool_use", 100, 20),
        resp([text("3503 tracks.")], "end_turn", 150, 10),
    ])
    agent = SQLAgent(client=client)
    agent._trace_obj = tracer
    r = agent.ask("How many tracks?")

    obs = [o for o in tracer._client.observations if isinstance(o, FakeObs)]
    kinds = [(o.kind, o.name) for o in obs]
    assert kinds[0] == ("agent", "sql-agent.question")
    assert kinds.count(("generation", "claude.messages.create")) == 2
    assert ("tool", "tool.run_sql") in kinds

    gens = [o for o in obs if o.kind == "generation"]
    assert gens[0].updates[0]["usage_details"] == {"input": 100, "output": 20}
    assert gens[1].updates[0]["metadata"] == {"stop_reason": "end_turn"}

    tool = next(o for o in obs if o.kind == "tool")
    assert tool.kwargs["input"] == {"query": "SELECT COUNT(*) FROM Track"}
    assert "3503" in tool.updates[0]["output"]
    assert tool.updates[0]["level"] == "DEFAULT"

    root = obs[0]
    assert root.updates[-1]["output"] == {"answer": "3503 tracks."}
    assert tracer._client.flushed == 1
    assert r.completed


def test_tool_error_is_marked_as_error_level(monkeypatch):
    tracer = make_tracer(monkeypatch)
    client = FakeClient([
        resp([tool_use("t1", "run_sql", query="DROP TABLE Track")], "tool_use"),
        resp([text("I can't do that.")], "end_turn"),
    ])
    agent = SQLAgent(client=client)
    agent._trace_obj = tracer
    agent.ask("delete it")
    tool = next(o for o in tracer._client.observations if isinstance(o, FakeObs) and o.kind == "tool")
    assert tool.updates[0]["level"] == "ERROR"


def test_traced_input_tokens_include_cache_reads_and_writes(monkeypatch):
    # Real gateway usage: most of the prompt is billed as cache tokens, so the plain input count is tiny.
    tracer = make_tracer(monkeypatch)
    usage = NS(input_tokens=2, output_tokens=162, cache_read_input_tokens=1071, cache_creation_input_tokens=651)
    client = FakeClient([NS(content=[text("done")], stop_reason="end_turn", usage=usage)])
    agent = SQLAgent(client=client)
    agent._trace_obj = tracer
    r = agent.ask("q")
    gen = next(o for o in tracer._client.observations if isinstance(o, FakeObs) and o.kind == "generation")
    assert gen.updates[0]["usage_details"] == {"input": 1724, "output": 162}
    assert r.input_tokens == 1724


def test_thinking_blocks_are_not_traced():
    from sql_agent.agent import _blocks_for_trace

    blocks = [NS(type="thinking", thinking="secret reasoning"), NS(type="text", text="hi")]
    out = _blocks_for_trace(blocks)
    assert out == [{"type": "text", "text": "hi"}]
