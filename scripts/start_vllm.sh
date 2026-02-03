#!/bin/bash
# vLLM 服务启动脚本
# 启动本地 Qwen2.5-7B-Instruct 推理服务

set -e

# 加载环境变量
if [ ! -f .env ]; then
    echo "错误: .env 文件不存在"
    exit 1
fi

source .env

# 检查模型路径
if [ -z "$LLM_MODEL_PATH" ]; then
    echo "错误: LLM_MODEL_PATH 未设置"
    exit 1
fi

if [ ! -d "$LLM_MODEL_PATH" ]; then
    echo "错误: 模型路径不存在: $LLM_MODEL_PATH"
    exit 1
fi

# 提取端口
PORT=$(echo "$LOCAL_LLM_BASE_URL" | grep -oP '(?<=:)\d+(?=/|$)' || echo "8000")

echo "================================"
echo "启动 vLLM 推理服务"
echo "================================"
echo "模型: $LLM_MODEL_PATH"
echo "端口: $PORT"
echo "URL: $LOCAL_LLM_BASE_URL"
echo ""

# 检查端口是否被占用
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "警告: 端口 $PORT 已被占用"
    read -p "是否继续? (y/N): " confirm
    if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 启动 vLLM
echo "启动 vLLM..."
vllm serve "$LLM_MODEL_PATH" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --gpu-memory-utilization 0.9 \
    --max-model-len 8192 \
    --trust-remote-code

# 如果服务异常退出
echo ""
echo "vLLM 服务已停止"
