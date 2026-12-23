#!/bin/sh
# usage: serve.sh [4b|2b]
size=${1:-4b}
root=$(cd "$(dirname "$0")/../.." && pwd)
big=4B; [ "$size" = 2b ] && big=2B
exec llama-server -m "$root/data/llm/qwen3.5-$size/Qwen3.5-$big-Q4_K_M.gguf" \
  --alias "qwen3.5-$size" --host 127.0.0.1 --port 8089 \
  -c 16384 -np 1 -ngl 99 --jinja --reasoning off
