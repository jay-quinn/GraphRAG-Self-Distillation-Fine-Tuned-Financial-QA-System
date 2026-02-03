#!/bin/bash
# 负样本生成脚本
# 使用 Gemini 2.0 Flash 生成多维度负难样本

set -e

echo "================================"
echo "负样本生成"
echo "================================"

# 加载环境变量
if [ ! -f .env ]; then
    echo "错误: .env 文件不存在"
    exit 1
fi

source .env

# 检查必需的环境变量
if [ -z "$GEMINI_API_KEY" ]; then
    echo "错误: 缺少 GEMINI_API_KEY 配置"
    exit 1
fi

# 配置路径
QA_FILE="data/qa/tatdqa_dataset_dev.json"
MARKDOWN_DIR="data/markdown"
OUTPUT_FILE="data/training/hard_negatives.json"
CACHE_DIR="data/training/.cache"

# 创建输出目录
mkdir -p "data/training"
mkdir -p "$CACHE_DIR"

echo "问答数据: $QA_FILE"
echo "文档目录: $MARKDOWN_DIR"
echo "输出文件: $OUTPUT_FILE"
echo "缓存目录: $CACHE_DIR"
echo ""

# 运行负样本生成
python src/negative_sampling/generate_negatives.py \
    --qa-file "$QA_FILE" \
    --markdown-dir "$MARKDOWN_DIR" \
    --output "$OUTPUT_FILE" \
    --cache-dir "$CACHE_DIR" \
    --rate-limit 10 \
    --max-retries 3

echo ""
echo "✓ 负样本生成完成"
echo "输出文件: $OUTPUT_FILE"
