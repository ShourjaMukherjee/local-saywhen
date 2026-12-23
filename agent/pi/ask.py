#!/usr/bin/env python3
"""Send one message to pi over RPC and print the reply as it streams."""

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

SYSTEM = "You are a voice assistant. Answer in one to three short spoken sentences. No markdown."

p = argparse.ArgumentParser()
p.add_argument("message")
p.add_argument("--model", default="qwen3.5-4b")
p.add_argument("--tools", default="", help="comma list, e.g. read,ls (default: none)")
p.add_argument("--cwd", default=".")
p.add_argument("--timeout", type=float, default=60)
a = p.parse_args()

cmd = [str(Path(__file__).resolve().parent / "pi.sh"), "--mode", "rpc", "--no-session",
       "--model", f"local/{a.model}", "--thinking", "off", "--system-prompt", SYSTEM,
       "--no-extensions", "--no-skills", "--no-context-files", "--no-approve"]
cmd += ["--tools", a.tools] if a.tools else ["--no-tools"]

pi = subprocess.Popen(cmd, cwd=a.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
pi.stdin.write(json.dumps({"type": "prompt", "message": a.message}).encode() + b"\n")
pi.stdin.flush()
# pi has no turn limit, and a small model can repeat tool calls forever
watchdog = threading.Timer(a.timeout, pi.kill)
watchdog.start()

error = "pi exited before finishing"
for line in pi.stdout:  # binary lines split on LF only, as the protocol requires
    event = json.loads(line)
    kind = event.get("type")
    if kind == "message_update" and event["assistantMessageEvent"]["type"] == "text_delta":
        print(event["assistantMessageEvent"]["delta"], end="", flush=True)
    elif kind == "tool_execution_start":
        print(f"[tool] {event['toolName']} {json.dumps(event['args'])}", file=sys.stderr)
    elif kind == "message_end" and event["message"]["role"] == "assistant":
        error = event["message"].get("errorMessage")
    elif kind == "response" and not event["success"]:
        error = event["error"]
        break
    elif kind == "agent_settled":
        break
watchdog.cancel()
print()
pi.stdin.close()
pi.wait()
sys.exit(error)
