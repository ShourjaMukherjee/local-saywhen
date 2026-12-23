"""Tools: Python functions the model may call."""

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import get_type_hints

JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


@dataclass
class Tool:
    name: str
    schema: dict  # what the model is told
    function: Callable


def tool(function: Callable) -> Tool:
    hints = get_type_hints(function)
    properties, required = {}, []
    for name, parameter in inspect.signature(function).parameters.items():
        if hints.get(name) not in JSON_TYPES:
            raise TypeError(f"{function.__name__}({name}): use str, int, float or bool")
        properties[name] = {"type": JSON_TYPES[hints[name]]}
        if parameter.default is parameter.empty:
            required.append(name)
    schema = {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": inspect.getdoc(function) or "",
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }
    return Tool(function.__name__, schema, function)


def run_tool(tools: dict[str, Tool], name: str, arguments: str) -> str:
    """Errors go back to the model as text, so that it can correct itself or tell the user."""
    if name not in tools:
        return f"Error: there is no tool named {name!r}"
    try:
        values = json.loads(arguments or "{}")
        properties = tools[name].schema["function"]["parameters"]["properties"]
        for key, value in values.items():
            expected = properties.get(key, {}).get("type")
            actual = JSON_TYPES.get(type(value))
            if expected and actual != expected and (expected, actual) != ("number", "integer"):
                return f"Error: {key} must be of type {expected}"
        return str(tools[name].function(**values))
    except Exception as error:  # noqa: BLE001  any tool failure is a result
        return f"Error: {type(error).__name__}: {error}"


def example_tools(notes_dir: Path) -> list[Tool]:
    notes = Path(notes_dir) / "notes.txt"

    @tool
    def current_time() -> str:
        """The current local date, weekday and time."""
        return datetime.now().astimezone().strftime("%A %d %B %Y, %H:%M %Z")

    @tool
    def add_note(text: str) -> str:
        """Save a short note for the user."""
        notes.parent.mkdir(parents=True, exist_ok=True)
        with notes.open("a", encoding="utf-8") as file:
            file.write(" ".join(text.split()) + "\n")
        return "Note saved."

    @tool
    def read_notes(last: int = 5) -> str:
        """The user's most recent notes, oldest first."""
        lines = notes.read_text(encoding="utf-8").splitlines() if notes.exists() else []
        return "\n".join(lines[-max(last, 1) :]) or "There are no notes."

    return [current_time, add_note, read_notes]
