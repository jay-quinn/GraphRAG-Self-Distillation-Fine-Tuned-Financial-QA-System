# 快速参考指南

## 常用命令

### 环境设置

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 文件
```

### 服务管理

```bash
# 启动 Neo4j
bash scripts/start_neo4j.sh

# 启动 vLLM
bash scripts/start_vllm.sh

# 检查服务状态
curl http://localhost:8000/v1/models  # vLLM
curl http://localhost:7474             # Neo4j
```

### 数据流程

```bash
# 1. 数据预处理
bash scripts/run_preprocessing.sh

# 2. 负样本生成
bash scripts/run_negative_sampling.sh

# 3. 数据集划分
python src/evaluation/split_dataset.py \
  --input data/training/hard_negatives.json \
  --output-dir data/splits

# 4. 模型微调
bash scripts/run_finetuning.sh

# 5. GraphRAG 构建
bash scripts/run_graphrag.sh

# 6. Neo4j 导入
bash scripts/run_neo4j_import.sh

# 7. 评估
bash scripts/run_evaluation.sh
```

### 一键运行

```bash
# 运行全部流程
bash scripts/run_all.sh all

# 交互式选择步骤
bash scripts/run_all.sh

# 仅运行集成测试
bash scripts/run_all.sh test
```

### 测试与验证

```bash
# 快速集成测试
python src/evaluation/integration_test.py --quick

# 完整集成测试
python src/evaluation/integration_test.py --full

# 验证模型加载
python src/finetuning/verify_model.py \
  --model-path models/bge-m3-finetuned
```

### 评估与分析

```bash
# 嵌入模型评估
python src/evaluation/embedding_eval.py \
  --model-path BAAI/bge-m3 \
  --test-data data/splits/test.jsonl \
  --output results/embedding_eval/original.json

# 端到端问答评估
python src/evaluation/e2e_qa_eval_v2.py \
  --model-path models/bge-m3-finetuned \
  --test-data data/splits/test_with_answers.jsonl \
  --llm-url http://localhost:8000/v1 \
  --output results/e2e_qa/result.json

# 对照实验
python src/evaluation/run_all_experiments_v2.py \
  --test-data data/splits/test_with_answers.jsonl \
  --output-dir results/experiments
```

## Neo4j Cypher 查询

### 基本查询

```cypher
// 查看所有实体类型
MATCH (n) RETURN DISTINCT labels(n)

// 查看实体数量
MATCH (n:__Entity__) RETURN count(n)

// 查看关系类型
MATCH ()-[r]->() RETURN DISTINCT type(r), count(r)

// 查看图谱统计
CALL apoc.meta.stats()
```

### 实体查询

```cypher
// 查询所有公司实体
MATCH (n:__Entity__)
WHERE n.name CONTAINS 'Inc' OR n.name CONTAINS 'Corp'
RETURN n LIMIT 25

// 查询特定公司
MATCH (n:__Entity__)
WHERE n.name CONTAINS 'Apple'
RETURN n

// 查询财务指标实体
MATCH (n:__Entity__)
WHERE n.description CONTAINS 'revenue' OR n.description CONTAINS 'income'
RETURN n LIMIT 25
```

### 关系查询

```cypher
// 查询公司的财务指标关系
MATCH (c:__Entity__)-[r:__REL__]->(m:__Entity__)
WHERE c.name CONTAINS 'Apple'
RETURN c, r, m LIMIT 50

// 查询特定时间段的财务数据
MATCH (e:__Entity__)-[r:__REL__]->()
WHERE e.description CONTAINS '2019'
RETURN e, r LIMIT 25

// 查询两跳关系
MATCH path = (a:__Entity__)-[*1..2]-(b:__Entity__)
WHERE a.name CONTAINS 'Revenue'
RETURN path LIMIT 10
```

### 图谱分析

```cypher
// 查询节点度数 (连接数)
MATCH (n:__Entity__)-[r]-()
RETURN n.name, count(r) as degree
ORDER BY degree DESC
LIMIT 10

// 查询社区 (连通分量)
CALL gds.wcc.stream('myGraph')
YIELD nodeId, componentId
RETURN componentId, count(nodeId) as size
ORDER BY size DESC

// 查询中心节点 (PageRank)
CALL gds.pageRank.stream('myGraph')
YIELD nodeId, score
RETURN gds.util.asNode(nodeId).name AS name, score
ORDER BY score DESC
LIMIT 10
```

### 清理操作

```cypher
// 删除所有节点和关系 (慎用!)
MATCH (n) DETACH DELETE n

// 删除特定类型的节点
MATCH (n:__Entity__)
WHERE n.name = 'test'
DETACH DELETE n

// 删除特定关系
MATCH ()-[r:__REL__]->()
WHERE r.description CONTAINS 'test'
DELETE r
```

## 目录结构

```
finan/
├── data/
│   ├── doc/dev/              # 原始文档
│   ├── qa/                   # 问答数据集
│   ├── markdown/             # Markdown 文档
│   ├── training/             # 训练数据
│   ├── splits/               # 数据集划分
│   ├── graphrag/             # GraphRAG 输出
│   └── neo4j/                # Neo4j 数据 (Docker)
├── src/
│   ├── preprocessing/        # 数据预处理
│   ├── negative_sampling/    # 负样本生成
│   ├── finetuning/           # 模型微调
│   ├── graphrag/             # GraphRAG 构建
│   ├── neo4j_import/         # Neo4j 导入
│   └── evaluation/           # 评估模块
├── models/                   # 微调模型
├── results/                  # 评估结果
├── scripts/                  # 自动化脚本
├── requirements.txt          # Python 依赖
├── .env                      # 环境配置
├── .env.example              # 环境配置示例
└── README.md                 # 项目文档
```

## 环境变量速查

| 变量 | 说明 | 示例 |
|------|------|------|
| `AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT` | Azure 文档服务端点 | `https://xxx.cognitiveservices.azure.com/` |
| `AZURE_DOCUMENT_INTELLIGENCE_KEY` | Azure API Key | `your_api_key` |
| `GEMINI_API_KEY` | Gemini API Key | `your_gemini_key` |
| `EMBEDDING_MODEL_PATH` | 原始嵌入模型路径 | `BAAI/bge-m3` |
| `LLM_MODEL_PATH` | LLM 模型路径 | `/home/models/Qwen2.5-7B-Instruct` |
| `FINETUNED_EMBEDDING_PATH` | 微调模型输出路径 | `./models/bge-m3-finetuned` |
| `NEO4J_URI` | Neo4j 连接 URI | `bolt://localhost:7687` |
| `NEO4J_USERNAME` | Neo4j 用户名 | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j 密码 | `your_password` |
| `LOCAL_LLM_BASE_URL` | vLLM 服务 URL | `http://localhost:8000/v1` |

## 故障排查

### 常见问题

1. **CUDA out of memory**
   - 降低 `batch_size`
   - 增加 `gradient_accumulation_steps`
   - 使用 FP16 精度

2. **Gemini API 速率限制**
   - 调整 `rate_limit` 参数
   - 使用缓存机制

3. **Neo4j 连接失败**
   - 检查服务状态: `docker ps`
   - 验证端口: `netstat -an | grep 7687`
   - 查看日志: `docker logs neo4j-finan-qa`

4. **vLLM 推理慢**
   - 检查 GPU 利用率: `nvidia-smi`
   - 增加 `--gpu-memory-utilization`
   - 考虑使用量化模型

5. **GraphRAG 索引失败**
   - 检查 vLLM 服务
   - 验证配置文件
   - 查看 Markdown 文件格式

### 日志位置

- vLLM: 终端输出
- Neo4j: `docker logs neo4j-finan-qa`
- GraphRAG: `data/graphrag/output/logs/`
- 训练日志: `models/bge-m3-finetuned/logs/`

### 清理数据

```bash
# 清理临时文件
rm -rf data/markdown/.cache
rm -rf data/training/.cache

# 清理 Neo4j 数据
docker rm -f neo4j-finan-qa
rm -rf data/neo4j

# 清理 GraphRAG 输出
rm -rf data/graphrag/output

# 清理结果
rm -rf results/*
```

## 性能优化

### GPU 内存优化

```python
# src/finetuning/config.py
per_device_train_batch_size = 4      # 降低批次大小
gradient_accumulation_steps = 8      # 增加梯度累积
fp16 = True                          # 使用 FP16
gradient_checkpointing = True        # 启用梯度检查点
```

### vLLM 优化

```bash
# 增加 GPU 利用率
vllm serve model --gpu-memory-utilization 0.95

# 限制序列长度
vllm serve model --max-model-len 4096

# 使用张量并行
vllm serve model --tensor-parallel-size 2
```

### Neo4j 优化

```bash
# 增加内存
-e NEO4J_dbms_memory_heap_max__size=8G
-e NEO4J_dbms_memory_pagecache_size=4G

# 批量导入
python src/neo4j_import/importer.py --batch-size 5000
```

## 更多资源

- [项目文档](README.md)
- [TAT-DQA Dataset](https://github.com/NExTplusplus/TAT-DQA)
- [BGE-M3](https://huggingface.co/BAAI/bge-m3)
- [GraphRAG](https://github.com/microsoft/graphrag)
- [Neo4j 文档](https://neo4j.com/docs/)
