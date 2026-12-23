"""Client for a local OpenAI-compatible chat endpoint (llama-server, mlx_lm.server).

A reply is a stream: text pieces (str) as they arrive, then the whole assistant message (dict).
"""

import json
import urllib.request
from collections.abc import Iterable, Iterator

# The server is on this machine, so a proxy from the environment must not catch the request.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ChatModel:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "local",
        dummy_key: str | None = None,
        timeout_s: float = 120,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if dummy_key:
            self.headers["Authorization"] = f"Bearer {dummy_key}"
        self.timeout_s = timeout_s

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[str | dict]:
        body = {"model": self.model, "messages": messages, "stream": True}
        if tools:
            body["tools"] = tools
        request = urllib.request.Request(self.url, json.dumps(body).encode(), self.headers)
        with _opener.open(request, timeout=self.timeout_s) as response:
            yield from parse_stream(response)


def parse_stream(lines: Iterable[bytes]) -> Iterator[str | dict]:
    """Read server-sent events. A tool call arrives in pieces that share an `index`."""
    text, calls, finished = [], {}, False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[len(b"data:") :].strip()
        if data == b"[DONE]":
            finished = True
            break
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError(f"model server: {event['error']}")
        if not event.get("choices"):
            continue  # a usage report
        choice = event["choices"][0]
        finished = finished or bool(choice.get("finish_reason"))
        delta = choice.get("delta") or {}
        if piece := delta.get("content"):
            text.append(piece)
            yield piece
        for part in delta.get("tool_calls") or []:
            function = part.get("function") or {}
            # Some servers send each call whole and without an index.
            index = part.get("index", len(calls) if function.get("name") else len(calls) - 1)
            call = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
            call["id"] = call["id"] or part.get("id") or ""
            call["name"] = call["name"] or function.get("name") or ""
            call["arguments"] += function.get("arguments") or ""
    if not finished:
        raise ConnectionError("the model stream stopped before the reply was complete")

    message = {"role": "assistant", "content": "".join(text)}
    if calls:
        message["tool_calls"] = [
            {
                "id": call["id"] or f"call_{index}",
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for index, call in sorted(calls.items())
        ]
    yield message
