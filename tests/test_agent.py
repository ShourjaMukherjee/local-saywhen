import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from saywhen.agent import Agent, ChatModel, SentenceSplitter, example_tools, sentences, tool
from saywhen.agent.loop import STEP_LIMIT_REPLY
from saywhen.agent.model import parse_stream
from saywhen.agent.tools import run_tool


def call(name, arguments="{}", id="c1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def reply(text="", *calls):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = list(calls)
    return message


class FakeModel:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def stream(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        message = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        yield from (message["content"][i : i + 3] for i in range(0, len(message["content"]), 3))
        yield message


@tool
def double(number: int) -> int:
    """Twice the number."""
    return number * 2


@tool
def broken() -> str:
    """Always fails."""
    raise ValueError("boom")


def results(agent):
    return [m["content"] for m in agent.messages if m["role"] == "tool"]


def roles(agent):
    return [m["role"] for m in agent.messages]


def test_plain_reply():
    pieces = []
    agent = Agent(FakeModel(reply("Hello there.")))
    assert agent.ask("hi", pieces.append) == "Hello there."
    assert len(pieces) > 1
    assert roles(agent) == ["system", "user", "assistant"]


def test_tool_call_then_text():
    model = FakeModel(reply("Let me see.", call("double", '{"number": 4}')), reply("Eight."))
    agent = Agent(model, [double])
    assert agent.ask("double 4") == "Let me see. Eight."
    assert model.seen[1][-1] == {"role": "tool", "tool_call_id": "c1", "content": "8"}


def test_two_calls_in_one_message():
    calls = call("double", '{"number": 1}', "a"), call("double", '{"number": 2}', "b")
    agent = Agent(FakeModel(reply("", *calls), reply("Done.")), [double])
    agent.ask("both")
    assert results(agent) == ["2", "4"]
    assert [m.get("tool_call_id") for m in agent.messages[3:5]] == ["a", "b"]


def test_tool_error_goes_to_the_model():
    agent = Agent(FakeModel(reply("", call("broken")), reply("It failed.")), [broken])
    assert agent.ask("try") == "It failed."
    assert results(agent) == ["Error: ValueError: boom"]


def test_step_limit():
    model = FakeModel(reply("", call("double", '{"number": 1}')))
    agent = Agent(model, [double], max_steps=6)
    assert agent.ask("loop") == STEP_LIMIT_REPLY
    assert len(model.seen) == 6
    assert len(results(agent)) == 6
    assert agent.messages[-1] == {"role": "assistant", "content": STEP_LIMIT_REPLY}


def test_failed_turn_is_removed():
    class Down:
        def stream(self, messages, tools):
            raise ConnectionError("down")

    agent = Agent(Down())
    with pytest.raises(ConnectionError):
        agent.ask("hi")
    assert roles(agent) == ["system"]


def test_history_cap_keeps_tool_results_with_their_calls():
    model = FakeModel(*[reply("", call("double", '{"number": 1}')), reply("ok")] * 5)
    agent = Agent(model, [double], max_turns=2)
    for n in range(5):
        agent.ask(f"turn {n}")
    for messages in model.seen:
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        asked = set()
        for m in messages:
            asked.update(c["id"] for c in m.get("tool_calls", []))
            assert m["role"] != "tool" or m["tool_call_id"] in asked
    assert [m["content"] for m in agent.messages if m["role"] == "user"] == ["turn 3", "turn 4"]


def test_schema_from_signature():
    @tool
    def mix(a: str, b: float, c: int = 1, d: bool = False) -> str:
        """Mix things."""
        return ""

    function = mix.schema["function"]
    assert (function["name"], function["description"]) == ("mix", "Mix things.")
    assert function["parameters"] == {
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "number"},
            "c": {"type": "integer"},
            "d": {"type": "boolean"},
        },
        "required": ["a", "b"],
    }


def test_unsupported_parameter_type():
    def bad(items: list) -> str:
        return ""

    with pytest.raises(TypeError):
        tool(bad)


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("nothing", "{}"),
        ("double", "{not json"),
        ("double", "[1]"),
        ("double", "{}"),
        ("double", '{"number": "4"}'),
        ("double", '{"number": true}'),
        ("double", '{"number": 1, "extra": 2}'),
    ],
)
def test_bad_calls_return_errors(name, arguments):
    assert run_tool({"double": double}, name, arguments).startswith("Error:")


def test_notes(tmp_path):
    tools = {t.name: t for t in example_tools(tmp_path / "notes")}
    assert run_tool(tools, "read_notes", "") == "There are no notes."
    run_tool(tools, "add_note", '{"text": "buy\\nmilk"}')
    run_tool(tools, "add_note", '{"text": "call Ana"}')
    assert run_tool(tools, "read_notes", "{}") == "buy milk\ncall Ana"
    assert run_tool(tools, "read_notes", '{"last": 1}') == "call Ana"
    assert run_tool(tools, "current_time", "")


def sse(*deltas, finish="stop"):
    events = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return (body + "data: [DONE]\n\n").encode()


def part(index, arguments, **first):
    function = {"arguments": arguments}
    if first:
        function["name"] = first["name"]
    piece = {"index": index, "function": function}
    if first:
        piece |= {"id": first["id"], "type": "function"}
    return {"tool_calls": [piece]}


SPLIT_CALLS = sse(
    {"role": "assistant", "content": None},
    {"content": "One "},
    {"content": "moment."},
    part(0, "", id="a", name="double"),
    part(0, '{"num'),
    part(1, '{"text": ', id="b", name="add_note"),
    part(0, 'ber": 4}'),
    part(1, '"hi"}'),
    finish="tool_calls",
)


def test_parse_split_tool_calls():
    *pieces, message = parse_stream(SPLIT_CALLS.splitlines(keepends=True))
    assert pieces == ["One ", "moment."]
    assert message == reply(
        "One moment.",
        call("double", '{"number": 4}', "a"),
        call("add_note", '{"text": "hi"}', "b"),
    )


def test_parse_whole_calls_without_index_or_id():
    whole = [{"function": {"name": n, "arguments": "{}"}} for n in ("x", "y")]
    *_, message = parse_stream(sse({"tool_calls": whole}).splitlines())
    assert message == reply("", call("x", id="call_0"), call("y", id="call_1"))


def test_parse_errors():
    with pytest.raises(ConnectionError):
        list(parse_stream([b'data: {"choices": [{"delta": {"content": "half"}}]}\n']))
    with pytest.raises(RuntimeError, match="too long"):
        list(parse_stream([b'data: {"error": {"message": "too long"}}\n']))


def test_client_against_a_local_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for start in range(0, len(SPLIT_CALLS), 7):
                self.wfile.write(SPLIT_CALLS[start : start + 7])
                self.wfile.flush()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        model = ChatModel(f"http://127.0.0.1:{server.server_port}/v1", "tiny", dummy_key="none")
        *_, message = model.stream([{"role": "user", "content": "hi"}], [double.schema])
    finally:
        server.shutdown()
        server.server_close()
    path, auth, body = requests[0]
    assert (path, auth) == ("/v1/chat/completions", "Bearer none")
    assert (body["model"], body["stream"], body["tools"]) == ("tiny", True, [double.schema])
    assert len(message["tool_calls"]) == 2


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello there. How are you? Fine!", ["Hello there.", "How are you?", "Fine!"]),
        ("It is 3.5 km. Go.", ["It is 3.5 km.", "Go."]),
        ("Dr. Roy met J. Doe at 3 p.m. today.", ["Dr. Roy met J. Doe at 3 p.m. today."]),
        ('He said "no." Then left...  Bye', ['He said "no."', "Then left...", "Bye"]),
        ("Shopping\n1. Milk\n", ["Shopping", "1. Milk"]),
        ("So am I. Good.", ["So am I.", "Good."]),
        ("   ", []),
    ],
)
def test_sentences(text, expected):
    assert list(sentences([text])) == expected
    assert list(sentences(text)) == expected  # one character at a time


def test_sentence_is_ready_at_the_following_space():
    splitter = SentenceSplitter()
    assert splitter.feed("It costs 3.") == []
    assert splitter.feed("5 euros.") == []
    assert splitter.feed(" Next") == ["It costs 3.5 euros."]
    assert splitter.flush() == ["Next"]
