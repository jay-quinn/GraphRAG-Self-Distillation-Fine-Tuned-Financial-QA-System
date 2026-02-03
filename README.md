# BGE-M3 + GraphRAG 金融问答系统

基于 TAT-DQA 数据集构建的端到端金融问答系统,结合领域微调的 BGE-M3 嵌入模型和 GraphRAG 知识图谱检索增强技术。

## 项目概述

本项目实现了一个完整的金融领域问答系统,包含以下核心能力:

- **PDF 文档预处理**: 使用 Azure Document Intelligence 提取表格和文本内容,转换为 Markdown 格式
- **负难样本生成**: 基于 Gemini 2.0 Flash 生成多维度负样本(时间、主体、语义、随机)
- **嵌入模型微调**: 使用对比学习微调 BGE-M3,提升金融领域检索能力
- **知识图谱构建**: 提取公司、财务指标、时间周期等实体及关系,构建 GraphRAG 索引
- **Neo4j 可视化**: 将知识图谱导入 Neo4j 进行交互式可视化和查询
- **完整评估体系**: 嵌入模型评估、端到端问答评估、统计显著性检验

## 系统架构

```
数据预处理 (PDF→Markdown) → 负样本生成 (Gemini) → 模型微调 (BGE-M3)
                                                          ↓
                        知识图谱构建 (GraphRAG) ← 微调嵌入模型
                                  ↓
                        Neo4j 导入与可视化
                                  ↓
                        端到端问答评估 (Qwen2.5-7B)
```

## 环境要求

### 硬件要求

- GPU: 24GB+ 显存 (推荐 A100/RTX 4090)
- 内存: 32GB+
- 硬盘: 100GB+ 可用空间

### 软件依赖

- Python 3.9+
- CUDA 11.8+ (GPU 加速)
- Neo4j 5.0+

## 快速开始

### 1. 安装依赖

```bash
# 克隆项目
git clone <repository_url>
cd finan

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 并配置为 `.env`:

```bash
cp .env.example .env
```

编辑 `.env` 文件,填写以下配置:

```env
# Azure Document Intelligence (文档转换)
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=your_endpoint
AZURE_DOCUMENT_INTELLIGENCE_KEY=your_key

# Google Gemini API (负样本生成)
GEMINI_API_KEY=your_api_key

# Neo4j (图谱可视化)
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password

# 本地模型路径
EMBEDDING_MODEL_PATH=/path/to/bge-m3
LLM_MODEL_PATH=/path/to/Qwen2.5-7B-Instruct

# 本地 LLM 服务 (vLLM)
LOCAL_LLM_BASE_URL=http://localhost:8000/v1
```

### 3. 启动本地服务

#### Neo4j 数据库

```bash
# Docker 方式
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/12345678 \
  neo4j:5.0

# 或使用本地安装
neo4j start
```

访问 http://localhost:7474 验证连接。

#### vLLM 推理服务 (可选,用于端到端问答)

```bash
# 启动 Qwen2.5-7B-Instruct 服务
vllm serve /home/models/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --gpu-memory-utilization 0.9
```

### 4. 运行完整流程

使用提供的一键运行脚本:

```bash
# 数据预处理 (PDF → Markdown)
bash scripts/run_preprocessing.sh

# 负样本生成
bash scripts/run_negative_sampling.sh

# 模型微调
bash scripts/run_finetuning.sh

# GraphRAG 构建
bash scripts/run_graphrag.sh

# Neo4j 导入
bash scripts/run_neo4j_import.sh

# 运行评估
bash scripts/run_evaluation.sh
```

或手动运行各步骤:

#### 步骤 1: 数据预处理

```bash
python src/preprocessing/batch_processor.py \
  --input data/doc/dev \
  --output data/markdown \
  --cache data/markdown/.cache
```

#### 步骤 2: 负样本生成

```bash
python src/negative_sampling/generate_negatives.py \
  --qa-file data/qa/tatdqa_dataset_dev.json \
  --markdown-dir data/markdown \
  --output data/training/hard_negatives.json \
  --cache-dir data/training/.cache
```

#### 步骤 3: 数据集划分

```bash
python src/evaluation/split_dataset.py \
  --input data/training/hard_negatives.json \
  --output-dir data/splits
```

#### 步骤 4: 模型微调

```bash
cd src/finetuning
bash train_bge_m3.sh
```

#### 步骤 5: GraphRAG 构建

```bash
# 初始化配置
python src/graphrag/init_config.py

# 准备输入数据
mkdir -p data/graphrag/input
cp data/markdown/*.md data/graphrag/input/

# 构建索引
cd data/graphrag
graphrag index --config ./config.yaml
```

#### 步骤 6: Neo4j 导入

```bash
python src/neo4j_import/importer.py \
  --parquet-dir data/graphrag/output/artifacts \
  --neo4j-uri bolt://localhost:7687 \
  --username neo4j \
  --password 12345678
```

#### 步骤 7: 运行评估

```bash
# 嵌入模型独立评估
python src/evaluation/embedding_eval.py \
  --model-path BAAI/bge-m3 \
  --test-data data/splits/test.jsonl \
  --output results/embedding_eval/original.json

python src/evaluation/embedding_eval.py \
  --model-path models/bge-m3-finetuned \
  --test-data data/splits/test.jsonl \
  --output results/embedding_eval/finetuned.json

# 端到端问答评估
python src/evaluation/e2e_qa_eval_v2.py \
  --model-path models/bge-m3-finetuned \
  --test-data data/splits/test_with_answers.jsonl \
  --llm-url http://localhost:8000/v1 \
  --output results/e2e_qa/baseline_cot_rerank.json

# 对照实验
python src/evaluation/run_all_experiments_v2.py
```

## 项目结构

```
finan/
├── data/                         # 数据目录
│   ├── doc/                      # 原始 PDF/JSON 文档
│   ├── qa/                       # 问答数据集
│   ├── markdown/                 # 转换后的 Markdown 文件
│   ├── training/                 # 训练数据和负样本
│   ├── splits/                   # 划分后的数据集
│   └── graphrag/                 # GraphRAG 输出
├── src/                          # 源代码
│   ├── preprocessing/            # 数据预处理
│   ├── negative_sampling/        # 负样本生成
│   ├── finetuning/               # 模型微调
│   ├── graphrag/                 # GraphRAG 构建
│   ├── neo4j_import/             # Neo4j 导入
│   └── evaluation/               # 评估模块
├── models/                       # 微调后的模型
├── results/                      # 评估结果
├── scripts/                      # 自动化脚本
├── requirements.txt              # Python 依赖
├── .env                          # 环境配置 (需手动创建)
└── README.md                     # 本文件
```

## 使用说明

### 集成测试

运行集成测试验证系统功能:

```bash
# 快速测试 (5 个样本)
python src/evaluation/integration_test.py --quick

# 完整测试
python src/evaluation/integration_test.py --full
```

### Neo4j 查询示例

在 Neo4j Browser (http://localhost:7474) 中运行:

```cypher
// 查询所有公司实体
MATCH (n:__Entity__) WHERE n.name CONTAINS 'Inc' RETURN n LIMIT 25

// 查询公司的财务指标关系
MATCH (c:__Entity__)-[r:__REL__]->(m:__Entity__)
WHERE c.name CONTAINS 'Apple'
RETURN c, r, m LIMIT 50

// 查询特定时间段的财务数据
MATCH (e:__Entity__)-[r:__REL__]->()
WHERE e.description CONTAINS '2019'
RETURN e, r LIMIT 25
```

### 评估指标说明

#### 嵌入模型评估

- **MRR** (Mean Reciprocal Rank): 正样本排名倒数的平均值
- **Recall@K**: 正样本出现在 Top-K 的比例
- **NDCG@K**: 归一化折损累积增益
- **Hit Rate@1**: 正样本排名第一的比例

#### 端到端问答评估

- **EM** (Exact Match): 精确匹配率
- **Token F1**: Token 级别的 F1 分数
- **数值容忍匹配**: 相对误差 ±0.5% 或绝对误差 ±0.01

### 对照实验组

| 实验组 | 嵌入模型 | 检索方式 | 说明 |
|--------|----------|----------|------|
| Baseline | BGE-M3 (原始) | 普通 RAG | 基线系统 |
| Exp-A | BGE-M3 (微调) | 普通 RAG | 验证微调效果 |
| Exp-B | BGE-M3 (原始) | GraphRAG | 验证 GraphRAG 效果 |
| Exp-C | BGE-M3 (微调) | GraphRAG | 完整系统 |


## 相关资源

- [TAT-DQA Dataset](https://github.com/NExTplusplus/TAT-DQA)
- [BGE-M3](https://huggingface.co/BAAI/bge-m3)
- [GraphRAG](https://github.com/microsoft/graphrag)
- [Qwen2.5](https://github.com/QwenLM/Qwen2.5)
- [Neo4j](https://neo4j.com/)

## 许可证

本项目遵循 MIT 许可证。详见 LICENSE 文件。

## 联系方式

如有问题或建议,请提交 Issue 或 Pull Request。

---

**注意**: 本项目仅供研究和学习使用,请勿用于生产环境或商业用途。
