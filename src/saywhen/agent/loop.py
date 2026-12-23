"""The parts of an agent harness, all visible here:

Loop: call the model, run the tools it asks for, call it again with the results.
Context: the message list sent at every call, capped so that it stays small.
Tools: functions described to the model by a JSON schema (tools.py).
Model adapter: turns a server's stream into text pieces and one message (model.py).
State: what lasts between turns; here only the message list, in memory.
Stop rule: a reply without tool calls, or a maximum number of model calls.
"""

from collections.abc import Callable, Iterable

from saywhen.agent.tools import Tool, run_tool

SYSTEM_PROMPT = (
    "You are a voice assistant on the user's Mac. Your replies are read aloud: "
    "answer in one or two short sentences of plain text, with no lists or markdown. "
    "Call a tool for the time, the date and the user's notes: never guess them, and never "
    "say that a note is saved unless you called add_note. "
    "Answer all other questions from your own knowledge."
)
STEP_LIMIT_REPLY = "I stopped because this needed too many steps."


class Agent:
    def __init__(
        self,
        model,
        tools: Iterable[Tool] = (),
        system: str = SYSTEM_PROMPT,
        max_steps: int = 6,
        max_turns: int = 10,
    ):
        self.model = model
        self.tools = {tool.name: tool for tool in tools}
        self.messages = [{"role": "system", "content": system}]
        self.max_steps = max_steps
        self.max_turns = max_turns

    def ask(self, text: str, on_text: Callable[[str], None] = lambda piece: None) -> str:
        """One user turn. Returns everything that was passed to `on_text`."""
        said = []

        def say(piece: str) -> None:
            said.append(piece)
            on_text(piece)

        self.messages.append({"role": "user", "content": text})
        self._trim()
        start = len(self.messages) - 1
        try:
            self._run(say)
        except BaseException:
            del self.messages[start:]  # a failed or interrupted turn must not stay half recorded
            raise
        return "".join(said)

    def _run(self, say: Callable[[str], None]) -> None:
        schemas = [tool.schema for tool in self.tools.values()]
        for _ in range(self.max_steps):
            message = self._call_model(schemas, say)
            self.messages.append(message)
            calls = message.get("tool_calls")
            if not calls:
                return
            if message["content"]:
                say(" ")  # keeps the text before a tool call apart from the text after it
            for call in calls:
                function = call["function"]
                result = run_tool(self.tools, function["name"], function["arguments"])
                self.messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": result}
                )
        self.messages.append({"role": "assistant", "content": STEP_LIMIT_REPLY})
        say(STEP_LIMIT_REPLY)

    def _call_model(self, schemas: list[dict], say: Callable[[str], None]) -> dict:
        for event in self.model.stream(self.messages, schemas):
            if isinstance(event, str):
                say(event)
            else:
                return event
        raise RuntimeError("the model returned no message")

    def _trim(self) -> None:
        """Drop whole turns, so a tool result never loses the call it answers."""
        turns = [i for i, message in enumerate(self.messages) if message["role"] == "user"]
        if len(turns) > self.max_turns:
            del self.messages[1 : turns[-self.max_turns]]
