#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="/home/models/Qwen2.5-7B-Instruct"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

if [ ! -d "$MODEL_PATH" ]; then
  echo "Error: model path not found: $MODEL_PATH" >&2
  exit 1
fi

# 检测可用 GPU 数量
TP_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    GPU_COUNT=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
  fi
  [ "$GPU_COUNT" -gt 0 ] && TP_SIZE="$GPU_COUNT"
fi

echo "Starting vLLM OpenAI-compatible server"
echo "  Model: $MODEL_PATH"
echo "  Port: $PORT"
echo "  Max model len: $MAX_MODEL_LEN"
echo "  Tensor parallel size: $TP_SIZE"

exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tensor-parallel-size "$TP_SIZE" \
  --max-model-len "$MAX_MODEL_LEN"
