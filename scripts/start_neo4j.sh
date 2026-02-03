#!/bin/bash
# Neo4j 启动脚本
# 使用 Docker 启动 Neo4j 数据库

set -e

# 加载环境变量
if [ ! -f .env ]; then
    echo "错误: .env 文件不存在"
    exit 1
fi

source .env

# 默认配置
NEO4J_VERSION="5.0"
CONTAINER_NAME="neo4j-finan-qa"

echo "================================"
echo "启动 Neo4j 数据库"
echo "================================"
echo "版本: $NEO4J_VERSION"
echo "容器名: $CONTAINER_NAME"
echo "URI: $NEO4J_URI"
echo "用户名: $NEO4J_USERNAME"
echo ""

# 检查容器是否已存在
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "容器已存在"
    # 检查是否正在运行
    if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo "容器正在运行"
        read -p "是否重启? (y/N): " confirm
        if [[ "$confirm" =~ ^[Yy]$ ]]; then
            echo "重启容器..."
            docker restart "$CONTAINER_NAME"
        fi
    else
        echo "启动现有容器..."
        docker start "$CONTAINER_NAME"
    fi
else
    echo "创建新容器..."
    # 创建数据目录
    mkdir -p data/neo4j/{data,logs,import,plugins}

    # 运行 Neo4j 容器
    docker run -d \
        --name "$CONTAINER_NAME" \
        -p 7474:7474 \
        -p 7687:7687 \
        -e NEO4J_AUTH="${NEO4J_USERNAME}/${NEO4J_PASSWORD}" \
        -e NEO4J_PLUGINS='["apoc", "graph-data-science"]' \
        -e NEO4J_dbms_memory_heap_max__size=4G \
        -e NEO4J_dbms_memory_pagecache_size=2G \
        -v "$(pwd)/data/neo4j/data:/data" \
        -v "$(pwd)/data/neo4j/logs:/logs" \
        -v "$(pwd)/data/neo4j/import:/import" \
        -v "$(pwd)/data/neo4j/plugins:/plugins" \
        neo4j:${NEO4J_VERSION}

    echo "容器已创建"
fi

# 等待服务启动
echo ""
echo "等待 Neo4j 启动..."
max_attempts=30
attempt=0

while [ $attempt -lt $max_attempts ]; do
    if curl -s http://localhost:7474 > /dev/null 2>&1; then
        echo "✓ Neo4j 启动成功"
        break
    fi
    attempt=$((attempt + 1))
    echo -n "."
    sleep 2
done

if [ $attempt -eq $max_attempts ]; then
    echo ""
    echo "错误: Neo4j 启动超时"
    echo "查看日志: docker logs $CONTAINER_NAME"
    exit 1
fi

echo ""
echo "================================"
echo "Neo4j 已就绪"
echo "================================"
echo "Browser: http://localhost:7474"
echo "Bolt: $NEO4J_URI"
echo "用户名: $NEO4J_USERNAME"
echo "密码: ********"
echo ""
echo "管理命令:"
echo "  停止: docker stop $CONTAINER_NAME"
echo "  启动: docker start $CONTAINER_NAME"
echo "  日志: docker logs -f $CONTAINER_NAME"
echo "  删除: docker rm -f $CONTAINER_NAME"
