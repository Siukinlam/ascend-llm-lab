#!/usr/bin/env bash
# vLLM-Ascend 生产级 OpenAI 兼容服务启动脚本（支持环境变量覆盖参数）
# 示例：
#   MODEL_PATH=/data/models/Qwen2.5-7B-Instruct SERVED_MODEL_NAME=qwen2.5-7b TP_SIZE=1 bash 04-serving-benchmark/launch_vllm_ascend.sh

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/data/models/Qwen2.5-7B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen2.5-7b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-1}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "[WARN] 本地目录不存在: ${MODEL_PATH}（若传入的是在线 Repo ID 可忽略此提示）"
fi

EXTRA_ARGS=()
if [[ "${ENABLE_PREFIX_CACHING}" == "true" ]]; then
  EXTRA_ARGS+=(--enable-prefix-caching)
fi

echo "============================================================"
echo "启动 vLLM-Ascend API 服务"
echo "  MODEL_PATH        : ${MODEL_PATH}"
echo "  SERVED_MODEL_NAME : ${SERVED_MODEL_NAME}"
echo "  LISTEN            : http://${HOST}:${PORT}/v1"
echo "  TP_SIZE           : ${TP_SIZE} | DTYPE: ${DTYPE}"
echo "  MAX_MODEL_LEN     : ${MAX_MODEL_LEN} | MAX_NUM_SEQS: ${MAX_NUM_SEQS}"
echo "  MEM_UTIL          : ${GPU_MEM_UTIL} | PREFIX_CACHING: ${ENABLE_PREFIX_CACHING}"
echo "============================================================"

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --trust-remote-code \
  "${EXTRA_ARGS[@]}"
