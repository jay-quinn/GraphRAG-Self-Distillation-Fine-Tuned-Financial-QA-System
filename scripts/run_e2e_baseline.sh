#!/usr/bin/env bash
# 运行端到端问答基线测试
# 配置: 原始 BGE-M3 + 普通 RAG + Qwen2.5-7B

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# 模型路径
ORIGINAL_BGE_M3="${ORIGINAL_BGE_M3:-BAAI/bge-m3}"
FINETUNED_BGE_M3="${FINETUNED_BGE_M3:-models/bge-m3-finance}"

# 索引路径
BASELINE_INDEX="models/rag/baseline_index.faiss"
FINETUNED_INDEX="models/rag/finetuned_index.faiss"

# LLM 配置
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
LLM_MODEL="${LLM_MODEL:-Qwen2.5-7B-Instruct}"

# 输出目录
mkdir -p results/e2e_qa models/rag

echo "=== 端到端问答基线测试 ==="

# 步骤1: 构建索引（如果不存在）
if [ ! -f "$BASELINE_INDEX" ]; then
    echo "构建 Baseline 索引 (原始 BGE-M3)..."
    python3 src/evaluation/build_rag_index.py \
        --model-path "$ORIGINAL_BGE_M3" \
        --output-path "$BASELINE_INDEX" \
        --markdown-dir data/markdown
fi

if [ ! -f "$FINETUNED_INDEX" ]; then
    echo "构建微调模型索引..."
    python3 src/evaluation/build_rag_index.py \
        --model-path "$FINETUNED_BGE_M3" \
        --output-path "$FINETUNED_INDEX" \
        --markdown-dir data/markdown
fi

# 步骤2: 运行基线测试
echo ""
echo "运行 Baseline 测试 (原始 BGE-M3 + 普通 RAG + Qwen2.5-7B)..."
python3 src/evaluation/e2e_qa_eval.py \
    --index-path "$BASELINE_INDEX" \
    --model-path "$ORIGINAL_BGE_M3" \
    --test-data data/splits/test_with_answers.jsonl \
    --output results/e2e_qa/baseline_qwen.json \
    --base-url "$LLM_BASE_URL" \
    --llm-model "$LLM_MODEL" \
    --top-k 5

echo ""
echo "=== 测试完成 ==="
echo "结果保存至: results/e2e_qa/baseline_qwen.json"
