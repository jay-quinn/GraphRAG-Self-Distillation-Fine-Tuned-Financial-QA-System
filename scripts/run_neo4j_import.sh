#!/bin/bash
# Neo4j 导入脚本
# 将 GraphRAG 输出导入 Neo4j 图数据库

set -e

echo "================================"
echo "Neo4j 图谱导入"
echo "================================"

# 加载环境变量
if [ ! -f .env ]; then
    echo "错误: .env 文件不存在"
    exit 1
fi

source .env

# 检查 Neo4j 连接
echo "检查 Neo4j 连接..."
if ! command -v cypher-shell &> /dev/null; then
    echo "警告: cypher-shell 未安装,跳过连接检查"
else
    if ! cypher-shell -u "$NEO4J_USERNAME" -p "$NEO4J_PASSWORD" -a "$NEO4J_URI" "RETURN 1" &> /dev/null; then
        echo "错误: 无法连接到 Neo4j"
        echo "请检查:"
        echo "  1. Neo4j 是否正在运行"
        echo "  2. 连接信息是否正确 (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)"
        exit 1
    fi
fi

echo "✓ Neo4j 连接正常"

# 配置路径
PARQUET_DIR="data/graphrag/output/artifacts"

# 检查输入文件
if [ ! -d "$PARQUET_DIR" ]; then
    echo "错误: GraphRAG 输出目录不存在"
    echo "请先运行: bash scripts/run_graphrag.sh"
    exit 1
fi

echo ""
echo "Parquet 目录: $PARQUET_DIR"
echo "Neo4j URI: $NEO4J_URI"
echo ""

# 运行导入
echo "开始导入..."
python src/neo4j_import/importer.py \
    --parquet-dir "$PARQUET_DIR" \
    --neo4j-uri "$NEO4J_URI" \
    --username "$NEO4J_USERNAME" \
    --password "$NEO4J_PASSWORD" \
    --batch-size 1000

echo ""
echo "✓ 导入完成"
echo ""
echo "访问 Neo4j Browser: http://localhost:7474"
echo "用户名: $NEO4J_USERNAME"
echo "密码: ********"
echo ""
echo "示例查询:"
echo "  MATCH (n:__Entity__) RETURN n LIMIT 25"
echo "  MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 50"
