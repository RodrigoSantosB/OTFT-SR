#!/usr/bin/env bash
# Serves Qwen4-35B-A3B (UD-IQ4_XS) with llama.cpp llama-server (OpenAI-compatible API on http://127.0.0.1:$PORT/v1).
# Expects LLAMA_DIR (default ~/llm) to contain llama.cpp/llama-server and models/<model>/<file>.gguf.
# --fit on spreads the model over GPU and CPU. The sampling flags below are server defaults; LLM-SR overrides temperature and top-p
# in every request. Usage: PORT=8080 scripts/serve/qwen4.sh
set -euo pipefail
DIR="${LLAMA_DIR:-$HOME/llm}"
export LD_LIBRARY_PATH="$DIR/llama.cpp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$DIR/llama.cpp/llama-server" \
  -m "$DIR/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --alias qwen4-35b \
  -c "${CTX:-32768}" \
  --fit on \
  -fa on \
  --jinja \
  -t 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --host 127.0.0.1 --port "${PORT:-8080}" \
  "$@"
