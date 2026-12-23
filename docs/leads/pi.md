# pi harness

pi 1.11.0 runs against a local model on the M3 (16 GB) through llama-server. No hosted API, no key.

- Repo: [earendil-works/pi](https://github.com/earendil-works/pi) (`badlogic/pi-mono` still clones)
- Package: `@earendil-works/pi-coding-agent`. The older `@mariozechner/...` name is no longer the one in the README.
- Source pointers below are in `third_party/pi-mono/packages/` at tag `v1.11.0`.

## Run it

    cd agent/pi && npm ci --ignore-scripts
    ./serve.sh 4b          # or 2b; 127.0.0.1:8089, keep it running
    ./pi.sh                # interactive
    ./ask.py "What is the capital of France?"
    ./ask.py --tools read --cwd /some/folder "Read config.txt and tell me the port."

Models go in `data/llm/qwen3.5-{4b,2b}/`:

| File | Source | Size |
|---|---|---|
| `Qwen3.5-4B-Q4_K_M.gguf` | `huggingface.co/unsloth/Qwen3.5-4B-GGUF` | 2.74 GB |
| `Qwen3.5-2B-Q4_K_M.gguf` | `huggingface.co/unsloth/Qwen3.5-2B-GGUF` | 1.28 GB |

`serve.sh` runs:

    llama-server -m <file> --alias qwen3.5-<size> --host 127.0.0.1 --port 8089 \
      -c 16384 -np 1 -ngl 99 --jinja --reasoning off

## What a harness is

The model only maps messages and tool schemas to text or tool calls. The harness is everything around that.

| Part | In pi | Where |
|---|---|---|
| Model API layer: one streaming interface over many providers | `pi-ai` | `ai/src/api/openai-completions.ts` |
| Agent loop | `pi-agent-core` | `agent/src/agent-loop.ts` |
| Tools, system prompt, sessions, compaction, extensions | `pi-coding-agent` | `coding-agent/src/core/` |
| Terminal UI | `pi-tui` | `tui/` |

Also installed as dependencies: `pi-mcp`, `pi-codemode`, `pi-schema`, `pi-telemetry`.

### One turn

`runLoop`, `agent/src/agent-loop.ts:172`:

1. Add queued user messages to the context.
2. Stream one assistant response (`streamAssistantResponse`, line 390).
3. If it holds tool calls, run them (`executeToolCalls`, line 518), append the results, go to 1.
4. If not, take follow-up messages; with none, stop.

Tool errors go back to the model as results. A response cut off by the token limit has its tool calls failed, not run. The loop has no maximum number of turns.

### Tools

- On by default: `read`, `bash`, `edit`, `write`. Also built in: `grep`, `find`, `ls`, `powershell`.
- `--tools a,b` replaces the set; `--no-tools` removes all.
- There is no sandbox. Tools reach whatever the user can reach (`coding-agent/docs/security.md`). The working folder is not a boundary.

### Context, sessions, compaction

- System prompt: built in sections (`core/system-prompt.ts:146`). `--system-prompt` replaces the base text.
- Context files: `AGENTS.md` or `CLAUDE.md` from the config folder, the working folder and its parents (`core/resource-loader.ts:215`). `-nc` turns this off.
- Sessions: JSONL tree, each entry pointing to its parent, so one file holds branches (`docs/session-format.md`). `--no-session` keeps it in memory.
- Compaction: when `contextTokens > contextWindow - reserveTokens`, older messages are replaced by a model-written summary (`core/compaction/compaction.ts:267`). The defaults (reserve 16384, keep 20000) do not fit a 16k window; `home/settings.json` sets 2048 and 4096.

### Extensions

TypeScript modules loaded into the pi process. `pi.registerTool({name, description, parameters, execute})` adds a tool; event hooks can block or change tool calls. Load with `-e file.ts`. See `docs/extensions.md`, and `examples/extensions/protected-paths.ts` and `permission-gate.ts` for guards.

### Run modes

| Mode | Flag | For |
|---|---|---|
| Interactive | none | a person |
| Print | `-p` | final text of one request |
| JSON | `--mode json` | events of one request |
| RPC | `--mode rpc` | long-lived process, commands on stdin, events on stdout |
| SDK | `createAgentSession()` | Node or Bun, in process |

A Python program should use RPC (`docs/rpc.md`). Records are JSON lines, split on LF only.

    > {"type":"prompt","message":"..."}
    < {"type":"response","command":"prompt","success":true,...}
    < {"type":"agent_start"} {"type":"turn_start"} {"type":"message_start",...}
    < {"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"The"}}
    < {"type":"tool_execution_start","toolName":"read","args":{"path":"config.txt"}}
    < {"type":"tool_execution_end","result":{...},"isError":false}
    < {"type":"message_end",...} {"type":"turn_end",...} {"type":"agent_end",...}
    < {"type":"agent_settled"}

Wait for `agent_settled`, not `agent_end`: retries and compaction can follow `agent_end`. A model failure shows as `errorMessage` on the assistant `message_end`, not as a failed response.

## Config

`pi.sh` sets `PI_CODING_AGENT_DIR=agent/pi/home`, so `~/.pi` is never created, and `PI_OFFLINE=1` (no startup network requests, per the docs; not checked with a network monitor).

`home/models.json` declares provider `local`. The key `unused` is a placeholder pi needs to list the model. `thinkingFormat: qwen-chat-template` with `--thinking off` keeps Qwen3.5 from reasoning before it answers.

## Measured

2026-12-23. Other llama-server processes were loaded on the machine (mostly idle), so treat speeds as rough.

llama-server alone:

| | 4B | 2B |
|---|---|---|
| Time to first token, short prompt, warm | 0.17 to 0.35 s | 0.12 to 0.29 s |
| Time to first token, 1017-token prompt | 3.5 s | 1.7 s |
| Generation | 27 tok/s | 31 to 33 tok/s |
| Resident memory (includes the mapped model file) | 3.4 to 3.7 GB | 1.5 GB |
| Memory footprint as macOS counts it | 1.1 to 1.3 GB | 0.6 GB |

The pi process adds about 150 MB and starts in 0.2 to 0.4 s.

Through pi in RPC mode. "Short" is the two-line voice prompt in `ask.py`; "default" is pi's coding prompt. Times are medians from sending the prompt to the first reply text, mostly with the prompt prefix already cached.

| Task | Tools, prompt | 4B pass | 4B first text | 2B pass | 2B first text |
|---|---|---|---|---|---|
| Plain question | none, short (114 tokens) | 3/3 | 0.5 s | 3/3 | 0.3 s |
| Plain question | 4 default, default (1550 tokens) | 2/2 | 4.8 s | 2/2 | 2.8 s |
| Read a named file, report a value | read, short | 4/5 | 2.7 s | 5/5 | 1.7 s |
| Same | read, default | 4/5 | 2.8 s | 5/5 | 2.0 s |
| Find which file holds a value, report it | read+ls, short | 4/5 | 6.7 s | 3/5 | 4.7 s |

Each case used a fresh temp folder and a random value.

## Limits of small models seen

- The model made a tool call in all 30 file tasks; the failures came after that.
- 4B asked for `/config.txt` instead of `config.txt`, got an error, and gave up (2 of 10).
- 4B listed the folder, read nothing and invented a value (1 of 5).
- 2B wandered through `/`, `/tmp` and other folders with `ls` until killed at 120 s (2 of 5).
- 2B made one tool call to answer "capital of France" when all default tools were on (1 of 2).
- Sample sizes are 2 to 5. They show failure types, not rates.

For voice: give no tools by default. Add narrow custom tools instead of `bash`, and a path guard before any file tool.

## What a voice assistant still needs

| Need | pi gives | To build |
|---|---|---|
| Speech per sentence | token deltas | buffer to sentence ends, send each to text-to-speech |
| Interruption | RPC `abort`, `steer`, `follow_up` (not tested here) | stop audio, send `abort`, note how much was actually spoken: pi's history does not know |
| Memory between turns | history inside one RPC process | keep one process open; `ask.py` starts a new one per message |
| Bounded replies | nothing | deadline and tool-call limit (`ask.py --timeout`, default 60 s) |
| Spoken style | `--system-prompt` | prompt, plus stripping any markdown that still appears |
| Safety | extension hooks | allowed paths, confirmation before actions |

If only chat plus two or three tools is needed, a loop of our own against llama-server is small. pi earns its place with sessions, compaction, abort and extensions.
