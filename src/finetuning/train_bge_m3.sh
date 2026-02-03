#!/usr/bin/env bash
# BGE-M3 金融领域微调训练脚本
#
# 使用 FlagEmbedding 框架进行统一微调（dense + sparse + colbert）
# 支持两种模式：
#   1. 带验证集的早停模式（推荐）：自动在验证集 loss 不下降时停止
#   2. 固定轮数模式：不使用验证集，训练指定轮数
#
# 适用于单卡 24GB GPU（A100/RTX 4090）
#
# 用法:
#   ./train_bge_m3.sh                    # 使用默认配置（早停模式）
#   EVAL_DATA="" ./train_bge_m3.sh       # 禁用验证集，使用固定轮数
#   TRAIN_DATA=/path/to/train.jsonl EVAL_DATA=/path/to/val.jsonl ./train_bge_m3.sh
#
# 环境变量:
#   CONFIG_FILE  - 配置文件路径（默认: bge_m3_config.yaml）
#   TRAIN_DATA   - 训练数据路径（默认: data/splits/train.jsonl）
#   EVAL_DATA    - 验证数据路径（默认: data/splits/val.jsonl，设为空禁用早停）
#   OUTPUT_DIR   - 模型输出目录（默认: models/bge-m3-finance）
#   MODEL_NAME   - 基础模型（默认: BAAI/bge-m3）
#   NUM_EPOCHS   - 训练轮数（默认: 10，配合早停；无验证集时建议 3）
#   LR           - 学习率（默认: 1e-5）
#   PATIENCE     - 早停 patience（默认: 3）

set -euo pipefail

# 获取项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# 配置参数（可通过环境变量覆盖）
CONFIG_FILE="${CONFIG_FILE:-bge_m3_config.yaml}"
TRAIN_DATA="${TRAIN_DATA:-$PROJECT_ROOT/data/splits/train.jsonl}"
EVAL_DATA="${EVAL_DATA:-$PROJECT_ROOT/data/splits/val.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/models/bge-m3-finance}"
CACHE_PATH="${CACHE_PATH:-$PROJECT_ROOT/data/training/cache}"
MODEL_NAME="${MODEL_NAME:-BAAI/bge-m3}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
LR="${LR:-1e-5}"
PATIENCE="${PATIENCE:-3}"

# 验证训练数据存在
if [[ ! -f "$TRAIN_DATA" ]]; then
    echo "错误: 训练数据不存在: $TRAIN_DATA"
    echo "请先运行数据转换脚本生成训练数据"
    exit 1
fi

# 统计训练数据量
TRAIN_SIZE=$(wc -l < "$TRAIN_DATA")
echo "=========================================="
echo "BGE-M3 金融领域微调"
echo "=========================================="
echo "训练数据: $TRAIN_DATA ($TRAIN_SIZE 条)"

# 检查验证数据
USE_EARLY_STOPPING=false
if [[ -n "$EVAL_DATA" && -f "$EVAL_DATA" ]]; then
    EVAL_SIZE=$(wc -l < "$EVAL_DATA")
    echo "验证数据: $EVAL_DATA ($EVAL_SIZE 条)"
    echo "模式: 早停模式 (patience=$PATIENCE)"
    USE_EARLY_STOPPING=true
elif [[ -n "$EVAL_DATA" ]]; then
    echo "警告: 验证数据不存在: $EVAL_DATA，使用固定轮数模式"
    EVAL_DATA=""
fi

if [[ "$USE_EARLY_STOPPING" == "false" ]]; then
    echo "模式: 固定轮数模式"
fi

echo "输出目录: $OUTPUT_DIR"
echo "基础模型: $MODEL_NAME"
echo "训练轮数: $NUM_EPOCHS"
echo "学习率:   $LR"
echo "=========================================="

# 创建输出目录
mkdir -p "$OUTPUT_DIR"
mkdir -p "$CACHE_PATH"

if [[ "$USE_EARLY_STOPPING" == "true" ]]; then
    # 使用带早停的训练器
    echo "使用早停训练器..."
    python "$SCRIPT_DIR/trainer_with_early_stopping.py" \
        --config "$SCRIPT_DIR/$CONFIG_FILE" \
        --model-name-or-path "$MODEL_NAME" \
        --train-data "$TRAIN_DATA" \
        --eval-data "$EVAL_DATA" \
        --output-dir "$OUTPUT_DIR" \
        --learning-rate "$LR" \
        --num-epochs "$NUM_EPOCHS" \
        --early-stopping-patience "$PATIENCE"
else
    # 使用原生 FlagEmbedding CLI（固定轮数）
    echo "使用固定轮数训练..."
    # 参数说明：
    #   --unified_finetuning: 启用统一微调（dense + sparse + colbert）
    #   --train_group_size 8: 每个 query 使用 1 正样本 + 7 负样本
    #   --temperature 0.02: InfoNCE 损失的温度参数
    #   --gradient_checkpointing: 显存优化
    #   --bf16: 使用 bfloat16 混合精度训练
    #   --sub_batch_size 4: 子批次大小，用于显存控制（应小于 train_group_size）
    #   --use_self_distill: 启用自蒸馏（需配合 unified_finetuning）
    #   --kd_loss_type m3_kd_loss: 使用 M3 蒸馏损失
    #   --self_distill_start_step 0: 从第 0 步开始自蒸馏

    # 构建基础参数
    TRAIN_ARGS=(
        --model_name_or_path "$MODEL_NAME"
        --train_data "$TRAIN_DATA"
        --output_dir "$OUTPUT_DIR"
        --cache_path "$CACHE_PATH"

        --train_group_size 8
        --query_max_len 256
        --passage_max_len 512
        --pad_to_multiple_of 8
        --same_dataset_within_batch
        --small_threshold 0
        --drop_threshold 0

        --unified_finetuning
        --normalize_embeddings
        --temperature 0.02
        --sentence_pooling_method cls

        --per_device_train_batch_size 1
        --gradient_accumulation_steps 16
        --learning_rate "$LR"
        --num_train_epochs "$NUM_EPOCHS"
        --warmup_ratio 0.1
        --weight_decay 0.01
        --max_grad_norm 1.0
        --logging_steps 20
        --save_steps 100
        --save_total_limit 3
        --dataloader_num_workers 2
        --dataloader_drop_last
        --seed 42

        --bf16
        --tf32 True
        --gradient_checkpointing
        --sub_batch_size -1

        --report_to none
        --eval_strategy no
        --overwrite_output_dir
    )

    # 如果配置文件包含自蒸馏配置，添加相应参数
    if [[ "$CONFIG_FILE" == *"distill"* ]]; then
        echo "检测到自蒸馏配置，启用自蒸馏参数..."
        TRAIN_ARGS+=(
            --use_self_distill
            --kd_loss_type m3_kd_loss
            --self_distill_start_step 0
        )
    fi

    # 使用 torchrun 启动训练（正确初始化分布式环境）
    torchrun --nproc_per_node=1 --master_port=$((29500 + RANDOM % 1000)) \
        -m FlagEmbedding.finetune.embedder.encoder_only.m3 "${TRAIN_ARGS[@]}"
fi

echo "=========================================="
echo "训练完成!"
echo "模型保存至: $OUTPUT_DIR"
echo "=========================================="
