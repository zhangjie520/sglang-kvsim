#!/usr/bin/env bash
# One-command 48GB GPU calibration script for ModelScope Studio / Notebook (Topic 3.2).
#
# Launches SGLang with `--page-size 64 --enable-metrics` across the official
# 4-policy (lru, slru, tlru, priority) x 4-capacity (64K, 128K, 256K, 512K) grid
# and writes a full PolicyGridReport JSON with official pass/excellent/0.5pp verdicts.
#
# Usage:
#   ./scripts/run_modelscope_studio_48gb.sh
#   MODEL_ID=Qwen/Qwen3-8B ./scripts/run_modelscope_studio_48gb.sh
#   ./scripts/run_modelscope_studio_48gb.sh --mock    # CPU dry-run verification

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_ID="${MODEL_ID:-${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}}"
PORT="${PORT:-30000}"
HOST="${HOST:-127.0.0.1}"
PAGE_SIZE="${PAGE_SIZE:-64}"
POLICIES="${POLICIES:-lru,slru,tlru,priority}"
CAPACITIES="${CAPACITIES:-65536,131072,262144,524288}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
TLRU_THRESHOLD_TOKENS="${TLRU_THRESHOLD_TOKENS:-65536}"
TLRU_NEXT_PROMPT_EST="${TLRU_NEXT_PROMPT_EST:-4096}"
MAX_TRACES="${MAX_TRACES:-5}"
STRIDE_S="${STRIDE_S:-30.0}"
TIME_SCALE="${TIME_SCALE:-0.05}"
REPLAY_MODE="${REPLAY_MODE:-recorded}"
TRACE_INPUT="${TRACE_INPUT:-${TRACE_PATH:-${REPO_ROOT}/data/demo_agentic_trace.json}}"
OUTPUT_JSON="${OUTPUT_JSON:-${REPO_ROOT}/results/gpu_calibration_48gb.json}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export SGLANG_USE_MODELSCOPE="${SGLANG_USE_MODELSCOPE:-true}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "$(dirname "${OUTPUT_JSON}")"

MODE_FLAG="--launch-sglang"
EXTRA_ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --time-scale "${TIME_SCALE}"
)

if [[ "${1:-}" == "--mock" ]]; then
  MODE_FLAG="--mock-server"
  EXTRA_ARGS=()
  shift
fi

echo "=== ModelScope 48GB GPU SGLang KV Cache Calibration ==="
echo "Model:       ${MODEL_ID}"
echo "Mode:        ${MODE_FLAG}"
echo "Page size:   ${PAGE_SIZE} (--enable-metrics enabled)"
echo "Policies:    ${POLICIES}"
echo "Capacities:  ${CAPACITIES}"
echo "Output JSON: ${OUTPUT_JSON}"

if [[ "${MODE_FLAG}" == "--launch-sglang" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
fi

INPUT_ARGS=()
if [[ "${MODE_FLAG}" == "--launch-sglang" && -f "${TRACE_INPUT}" ]]; then
  INPUT_ARGS=(--input "${TRACE_INPUT}" --max-traces "${MAX_TRACES}" --stride-s "${STRIDE_S}")
fi

exec "${PYTHON_BIN}" "${REPO_ROOT}/scripts/calibrate_sglang_gpu.py" \
  "${MODE_FLAG}" \
  --model "${MODEL_ID}" \
  --page-size "${PAGE_SIZE}" \
  --policies "${POLICIES}" \
  --capacities "${CAPACITIES}" \
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}" \
  --tlru-threshold-tokens "${TLRU_THRESHOLD_TOKENS}" \
  --tlru-next-prompt-estimate-tokens "${TLRU_NEXT_PROMPT_EST}" \
  --replay-mode "${REPLAY_MODE}" \
  --output "${OUTPUT_JSON}" \
  "${INPUT_ARGS[@]+"${INPUT_ARGS[@]}"}" \
  "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}" \
  "$@"
