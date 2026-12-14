#!/usr/bin/env bash
# Batch LLM-SR runs on the synthetic p-OTFT datasets (Org1-Org4) x {norag, rag} with a
# locally served model (llama.cpp llama-server, OpenAI-compatible API).
#
# Usage:  scripts/run_llm_comparison.sh qwen4|mistral7b      (from the repository root)
# Env:    SEEDS="7"          space-separated seeds (default: 7)
#         MAX_SAMPLES=100    samples per run
#         ORGS="1 2 3 4"     organisations to run
#         VARIANTS="norag rag"
#         PORT=8080          llama-server port (must be free; only one server at a time)
#         LOG_ROOT=...       where run directories go (default: logs/otft/budget100). Budgets above
#                            100 must use their own folder, e.g. logs/otft/budget1k, so the
#                            100-sample runs are never touched.
#         PYTHON=python      interpreter with the requirements installed
#         RUN_TAG=""         optional suffix appended to each run directory name
#         DRY_RUN=1          only list the run directories and commands; no server is started
#         NGL=99|fit         passed through to scripts/serve/mistral7b.sh (fit = partial GPU offload)
#         LLAMA_DIR=~/llm    folder with llama.cpp/ and models/ used by scripts/serve/*.sh
#
# Logs go to $LOG_ROOT/org{N}_{model}_{norag|rag}_s{seed}${RUN_TAG}. Runs whose log dir already
# holds >= MAX_SAMPLES sample files are skipped (resumable); an incomplete dir is moved
# aside to <dir>.incomplete-<timestamp> and the run is redone from zero (LLM-SR cannot resume
# a run midway). See docs/REPRODUCIBILITY.md.
set -euo pipefail

MODEL_KEY="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
case "$MODEL_KEY" in
  qwen4)     SERVER_SCRIPT="$SCRIPT_DIR/serve/qwen4.sh";     MODEL_ALIAS="qwen4-35b" ;;
  mistral7b) SERVER_SCRIPT="$SCRIPT_DIR/serve/mistral7b.sh"; MODEL_ALIAS="mistral-7b-instruct-v0.3" ;;
  *) echo "usage: $0 qwen4|mistral7b" >&2; exit 2 ;;
esac

PYTHON="${PYTHON:-python}"
SEEDS="${SEEDS:-7}"
MAX_SAMPLES="${MAX_SAMPLES:-100}"
ORGS="${ORGS:-1 2 3 4}"
VARIANTS="${VARIANTS:-norag rag}"
PORT="${PORT:-8080}"
BASE_URL="http://127.0.0.1:${PORT}/v1"
DEFAULT_LOG_ROOT="$REPO/logs/otft/budget100"
LOG_ROOT="${LOG_ROOT:-$DEFAULT_LOG_ROOT}"
RUN_TAG="${RUN_TAG:-}"
DRY_RUN="${DRY_RUN:-0}"
if [ "$MAX_SAMPLES" -gt 100 ] && [ "$(realpath -m "$LOG_ROOT")" = "$(realpath -m "$DEFAULT_LOG_ROOT")" ]; then
  echo "MAX_SAMPLES=$MAX_SAMPLES would write next to the 100-sample runs in $DEFAULT_LOG_ROOT." >&2
  echo "Set LOG_ROOT to a separate folder, e.g. LOG_ROOT=$REPO/logs/otft/budget1k" >&2
  exit 2
fi
[ "$DRY_RUN" = 1 ] || mkdir -p "$LOG_ROOT"
SERVER_LOG="$LOG_ROOT/llama_server_${MODEL_KEY}_$(date +%Y%m%d_%H%M%S).log"

if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "A server already answers on port $PORT; stop it first (only one server at a time)." >&2
  exit 1
fi

runner_for() {
  echo "scripts/otft/run_synthetic_org$1.py"
}

count_samples() {
  local dir="$1/samples"
  [ -d "$dir" ] || { echo 0; return; }
  find "$dir" -maxdepth 1 -name 'samples_*.json' | wc -l
}

# Collect pending runs first so the server is not started when everything is done.
PENDING=()
for seed in $SEEDS; do
  for org in $ORGS; do
    for variant in $VARIANTS; do
      log_dir="$LOG_ROOT/org${org}_${MODEL_KEY}_${variant}_s${seed}${RUN_TAG}"
      if [ "$(count_samples "$log_dir")" -ge "$MAX_SAMPLES" ]; then
        echo "skip (complete): $log_dir"
      else
        PENDING+=("$org|$variant|$seed")
      fi
    done
  done
done
[ "${#PENDING[@]}" -gt 0 ] || { echo "All runs complete."; exit 0; }

if [ "$DRY_RUN" = 1 ]; then
  echo "DRY RUN: $MODEL_KEY, MAX_SAMPLES=$MAX_SAMPLES, LOG_ROOT=$LOG_ROOT"
  for item in "${PENDING[@]}"; do
    IFS='|' read -r org variant seed <<<"$item"
    rag=""; [ "$variant" = rag ] && rag=" --use-rag"
    echo "  $LOG_ROOT/org${org}_${MODEL_KEY}_${variant}_s${seed}${RUN_TAG}  <-  $(runner_for "$org") --model $MODEL_ALIAS --max-samples $MAX_SAMPLES --seed $seed$rag"
  done
  exit 0
fi

echo "Starting $SERVER_SCRIPT on port $PORT (log: $SERVER_LOG)"
PORT="$PORT" setsid "$SERVER_SCRIPT" -np 4 >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
stop_server() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Stopping llama-server (pid $SERVER_PID)"
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
  fi
}
trap stop_server EXIT INT TERM

for i in $(seq 1 360); do
  if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "llama-server exited; see $SERVER_LOG" >&2; exit 1; fi
  [ "$i" -eq 360 ] && { echo "llama-server not healthy after 30 min" >&2; exit 1; }
  sleep 5
done
echo "Server healthy."

FAILED=0
for item in "${PENDING[@]}"; do
  IFS='|' read -r org variant seed <<<"$item"
  log_dir="$LOG_ROOT/org${org}_${MODEL_KEY}_${variant}_s${seed}${RUN_TAG}"
  if [ -d "$log_dir" ]; then
    mv "$log_dir" "${log_dir}.incomplete-$(date +%Y%m%d_%H%M%S)"
  fi
  mkdir -p "$log_dir"
  rag_flag=()
  [ "$variant" = rag ] && rag_flag=(--use-rag)
  runner="$(runner_for "$org")"
  echo "[$(date '+%F %T')] org$org $MODEL_KEY $variant seed=$seed -> $log_dir"
  if (cd "$REPO" && "$PYTHON" "$runner" \
        --llm-backend openai --base-url "$BASE_URL" --model "$MODEL_ALIAS" \
        --temperature 0.8 --top-p 0.9 \
        --max-samples "$MAX_SAMPLES" --seed "$seed" "${rag_flag[@]}" \
        --log-directory "$log_dir") >"$log_dir/stdout.log" 2>&1; then
    echo "  done: $(count_samples "$log_dir") sample files"
  else
    echo "  FAILED (see $log_dir/stdout.log)" >&2
    FAILED=$((FAILED + 1))
  fi
done
echo "Finished; failed runs: $FAILED"
exit "$FAILED"
