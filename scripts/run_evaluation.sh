#!/bin/bash
# 评估脚本
# 运行完整的评估流程

set -e

echo "================================"
echo "评估流程"
echo "================================"

# 加载环境变量
if [ ! -f .env ]; then
    echo "错误: .env 文件不存在"
    exit 1
fi

source .env

# 创建结果目录
mkdir -p results/embedding_eval
mkdir -p results/e2e_qa
mkdir -p results/experiments

echo ""
echo "=== 步骤 1: 嵌入模型独立评估 ==="
echo ""

# 原始模型评估
echo "评估原始 BGE-M3..."
python src/evaluation/embedding_eval.py \
    --model-path BAAI/bge-m3 \
    --test-data data/splits/test.jsonl \
    --output results/embedding_eval/original_bge_m3.json

# 微调模型评估
if [ -d "${FINETUNED_EMBEDDING_PATH}" ]; then
    echo ""
    echo "评估微调 BGE-M3..."
    python src/evaluation/embedding_eval.py \
        --model-path "${FINETUNED_EMBEDDING_PATH}" \
        --test-data data/splits/test.jsonl \
        --output results/embedding_eval/finetuned_bge_m3.json

    # 生成对比报告
    echo ""
    echo "生成对比报告..."
    python src/evaluation/embedding_eval.py \
        --compare \
        --baseline results/embedding_eval/original_bge_m3.json \
        --experiment results/embedding_eval/finetuned_bge_m3.json \
        --output results/embedding_eval/comparison_report.md
else
    echo "警告: 微调模型不存在,跳过微调模型评估"
fi

echo ""
echo "=== 步骤 2: 端到端问答评估 ==="
echo ""

# 检查 vLLM 服务
if ! curl -s "$LOCAL_LLM_BASE_URL/models" > /dev/null 2>&1; then
    echo "警告: vLLM 服务未运行,跳过端到端评估"
    echo "要运行端到端评估,请先启动 vLLM:"
    echo "  vllm serve $LLM_MODEL_PATH --host 0.0.0.0 --port 8000"
else
    # 扩展测试集 (添加答案信息)
    if [ ! -f "data/splits/test_with_answers.jsonl" ]; then
        echo "扩展测试集..."
        python src/evaluation/extend_test_with_answers.py \
            --test-file data/splits/test.jsonl \
            --qa-file data/qa/tatdqa_dataset_dev.json \
            --output data/splits/test_with_answers.jsonl
    fi

    # 运行基线测试
    echo ""
    echo "运行基线测试 (原始 BGE-M3 + CoT + Reranker)..."
    python src/evaluation/e2e_qa_eval_v2.py \
        --model-path BAAI/bge-m3 \
        --test-data data/splits/test_with_answers.jsonl \
        --llm-url "$LOCAL_LLM_BASE_URL" \
        --output results/e2e_qa/baseline_cot_rerank.json \
        --top-k 5 \
        --use-reranker

    # 运行微调模型测试
    if [ -d "${FINETUNED_EMBEDDING_PATH}" ]; then
        echo ""
        echo "运行微调模型测试..."
        python src/evaluation/e2e_qa_eval_v2.py \
            --model-path "${FINETUNED_EMBEDDING_PATH}" \
            --test-data data/splits/test_with_answers.jsonl \
            --llm-url "$LOCAL_LLM_BASE_URL" \
            --output results/e2e_qa/finetuned_cot_rerank.json \
            --top-k 5 \
            --use-reranker
    fi
fi

echo ""
echo "=== 步骤 3: 对照实验 ==="
echo ""

# 检查是否可以运行对照实验
if [ ! -d "${FINETUNED_EMBEDDING_PATH}" ]; then
    echo "警告: 微调模型不存在,跳过对照实验"
elif ! curl -s "$LOCAL_LLM_BASE_URL/models" > /dev/null 2>&1; then
    echo "警告: vLLM 服务未运行,跳过对照实验"
else
    echo "运行完整对照实验 (Baseline, Exp-A, Exp-B, Exp-C)..."
    python src/evaluation/run_all_experiments_v2.py \
        --test-data data/splits/test_with_answers.jsonl \
        --output-dir results/experiments

    echo ""
    echo "生成实验分析报告..."
    python src/evaluation/experiment_analysis.py \
        --results-dir results/experiments \
        --output results/experiments/analysis_report.md
fi

echo ""
echo "================================"
echo "✓ 评估完成"
echo "================================"
echo ""
echo "结果目录:"
echo "  - 嵌入模型评估: results/embedding_eval/"
echo "  - 端到端问答: results/e2e_qa/"
echo "  - 对照实验: results/experiments/"
echo ""
echo "查看报告:"
echo "  cat results/embedding_eval/comparison_report.md"
echo "  cat results/experiments/analysis_report.md"
