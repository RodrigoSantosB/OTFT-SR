#!/usr/bin/env bash
# Serves Mistral-7B-Instruct-v0.3 (Q4_K_M) with llama.cpp llama-server (OpenAI-compatible API on http://127.0.0.1:$PORT/v1).
# Expects LLAMA_DIR (default ~/llm) to contain llama.cpp/llama-server and models/<model>/<file>.gguf.
# the whole model on the GPU (-ngl 99, ~4.4 GB + KV cache); NGL=fit splits GPU/CPU. The sampling flags below are server defaults; LLM-SR overrides temperature and top-p
# in every request. Usage: PORT=8080 scripts/serve/mistral7b.sh
set -euo pipefail
DIR="${LLAMA_DIR:-$HOME/llm}"
export LD_LIBRARY_PATH="$DIR/llama.cpp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ "${NGL:-99}" = fit ]; then GPU_ARGS=(--fit on); else GPU_ARGS=(-ngl "${NGL:-99}"); fi

exec "$DIR/llama.cpp/llama-server" \
  -m "$DIR/models/Mistral-7B-Instruct-v0.3/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf" \
  --alias mistral-7b-instruct-v0.3 \
  -c "${CTX:-16384}" \
  "${GPU_ARGS[@]}" \
  -np "${NP:-4}" \
  -fa on \
  --jinja \
  -t 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --host 127.0.0.1 --port "${PORT:-8080}" \
  "$@"
