#!/bin/bash
# 模型微调脚本
# 使用对比学习微调 BGE-M3 嵌入模型

set -e

echo "================================"
echo "BGE-M3 模型微调"
echo "================================"

# 加载环境变量
if [ ! -f .env ]; then
    echo "错误: .env 文件不存在"
    exit 1
fi

source .env

# 配置路径
TRAIN_DATA="data/splits/train.jsonl"
VAL_DATA="data/splits/val.jsonl"
OUTPUT_DIR="${FINETUNED_EMBEDDING_PATH:-./models/bge-m3-finetuned}"

# 检查数据文件
if [ ! -f "$TRAIN_DATA" ]; then
    echo "错误: 训练数据不存在,请先运行数据划分脚本"
    echo "运行: python src/evaluation/split_dataset.py"
    exit 1
fi

echo "训练数据: $TRAIN_DATA"
echo "验证数据: $VAL_DATA"
echo "输出目录: $OUTPUT_DIR"
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 进入微调目录
cd src/finetuning

# 运行训练脚本
echo "开始训练..."
bash train_bge_m3.sh

cd ../..

echo ""
echo "✓ 模型微调完成"
echo "微调模型保存在: $OUTPUT_DIR"
echo ""
echo "验证模型加载:"
python src/finetuning/verify_model.py --model-path "$OUTPUT_DIR"
