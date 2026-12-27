#!/usr/bin/env bash
# 生产级阶梯并发压测脚本（依赖 vllm bench serve 或 benchmark_serving.py）
# 用法：
#   MODEL_PATH=/data/models/Qwen2.5-7B-Instruct SERVED_MODEL_NAME=qwen2.5-7b bash 04-serving-benchmark/benchmark_concurrency.sh

set -euo pipefail

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL_PATH="${MODEL_PATH:-/data/models/Qwen2.5-7B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen2.5-7b}"
INPUT_LEN="${INPUT_LEN:-1024}"
OUTPUT_LEN="${OUTPUT_LEN:-512}"
CONCURRENCIES="${CONCURRENCIES:-1 10 20 50}"
OUT_DIR="${OUT_DIR:-logs/bench_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "开始阶梯并发压测 -> 结果目录: ${OUT_DIR}"
echo "  TARGET     : http://${HOST}:${PORT}"
echo "  MODEL      : ${SERVED_MODEL_NAME} (${MODEL_PATH})"
echo "  IO LENGTH  : input=${INPUT_LEN}, output=${OUTPUT_LEN}"
echo "  LEVELS     : ${CONCURRENCIES}"
echo "============================================================"

for conc in ${CONCURRENCIES}; do
  num_prompts=$((conc * 4))
  if (( num_prompts < 10 )); then
    num_prompts=10
  fi

  echo ""
  echo ">>> [并发=${conc}] 发送 ${num_prompts} 条随机长度请求..."
  vllm bench serve \
    --backend openai-chat \
    --host "${HOST}" \
    --port "${PORT}" \
    --endpoint /v1/chat/completions \
    --model "${SERVED_MODEL_NAME}" \
    --tokenizer "${MODEL_PATH}" \
    --dataset-name random \
    --random-input-len "${INPUT_LEN}" \
    --random-output-len "${OUTPUT_LEN}" \
    --max-concurrency "${conc}" \
    --num-prompts "${num_prompts}" \
    --save-result \
    --result-dir "${OUT_DIR}" \
    --result-filename "bench_c${conc}.json" \
    2>&1 | tee "${OUT_DIR}/bench_c${conc}.log"
done

echo ""
echo "[DONE] 所有并发档位压测完成！结果保存在: ${OUT_DIR}"
