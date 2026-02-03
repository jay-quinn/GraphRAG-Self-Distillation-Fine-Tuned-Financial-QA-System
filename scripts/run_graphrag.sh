#!/bin/bash
# GraphRAG 构建脚本
# 使用本地 Qwen2.5-7B-Instruct 构建知识图谱

set -e

echo "================================"
echo "GraphRAG 知识图谱构建"
echo "================================"

# 加载环境变量
if [ ! -f .env ]; then
    echo "错误: .env 文件不存在"
    exit 1
fi

source .env

# 检查 vLLM 服务
echo "检查 vLLM 服务..."
if ! curl -s "$LOCAL_LLM_BASE_URL/models" > /dev/null 2>&1; then
    echo "警告: vLLM 服务未运行"
    echo "请先启动 vLLM:"
    echo "  vllm serve $LLM_MODEL_PATH --host 0.0.0.0 --port 8000"
    read -p "按回车继续或 Ctrl+C 退出..."
fi

# 配置路径
GRAPHRAG_DIR="data/graphrag"
INPUT_DIR="$GRAPHRAG_DIR/input"
OUTPUT_DIR="$GRAPHRAG_DIR/output"

# 创建目录
mkdir -p "$INPUT_DIR"
mkdir -p "$OUTPUT_DIR"

# 步骤 1: 初始化配置
echo ""
echo "步骤 1: 初始化 GraphRAG 配置..."
python src/graphrag/init_config.py

# 步骤 2: 准备输入数据
echo ""
echo "步骤 2: 准备输入数据..."
if [ -d "data/markdown" ]; then
    echo "复制 Markdown 文件到 $INPUT_DIR"
    cp data/markdown/*.md "$INPUT_DIR/" 2>/dev/null || true

    file_count=$(ls -1 "$INPUT_DIR"/*.md 2>/dev/null | wc -l)
    echo "已复制 $file_count 个文件"
else
    echo "警告: data/markdown 目录不存在,请先运行数据预处理"
    exit 1
fi

# 步骤 3: 构建索引
echo ""
echo "步骤 3: 构建 GraphRAG 索引..."
echo "这可能需要较长时间,请耐心等待..."
cd "$GRAPHRAG_DIR"

graphrag index --config ./config.yaml --verbose

cd ../..

# 步骤 4: 验证输出
echo ""
echo "步骤 4: 验证输出文件..."
if [ -d "$OUTPUT_DIR/artifacts" ]; then
    echo "✓ 索引构建成功"
    echo "输出目录: $OUTPUT_DIR/artifacts"
    echo ""
    echo "生成的文件:"
    ls -lh "$OUTPUT_DIR/artifacts/"*.parquet 2>/dev/null || echo "  (未找到 parquet 文件)"
else
    echo "✗ 索引构建失败"
    exit 1
fi

echo ""
echo "✓ GraphRAG 构建完成"
