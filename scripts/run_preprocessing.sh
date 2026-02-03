#!/bin/bash
# 数据预处理脚本: PDF/JSON 转 Markdown
# 使用 Azure Document Intelligence 提取文档内容

set -e

echo "================================"
echo "数据预处理: PDF → Markdown"
echo "================================"

# 加载环境变量
if [ ! -f .env ]; then
    echo "错误: .env 文件不存在,请先配置环境变量"
    exit 1
fi

source .env

# 检查必需的环境变量
if [ -z "$AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT" ] || [ -z "$AZURE_DOCUMENT_INTELLIGENCE_KEY" ]; then
    echo "错误: 缺少 Azure Document Intelligence 配置"
    exit 1
fi

# 配置路径
INPUT_DIR="data/doc/dev"
OUTPUT_DIR="data/markdown"
CACHE_DIR="data/markdown/.cache"

# 创建输出目录
mkdir -p "$OUTPUT_DIR"
mkdir -p "$CACHE_DIR"

echo "输入目录: $INPUT_DIR"
echo "输出目录: $OUTPUT_DIR"
echo "缓存目录: $CACHE_DIR"
echo ""

# 运行批量处理
python src/preprocessing/batch_processor.py \
    --input "$INPUT_DIR" \
    --output "$OUTPUT_DIR" \
    --cache "$CACHE_DIR" \
    --batch-size 10 \
    --max-workers 4

echo ""
echo "✓ 数据预处理完成"
echo "输出文件: $OUTPUT_DIR/*.md"
