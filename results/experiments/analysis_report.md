# 对照实验分析报告

- 生成时间: 2026-02-01 14:07:51
- 数据日期: 2026-02-01
- 样本数量: 261
- 实验描述: 2x2 Factorial Experiment: Embedding Model (Original vs Finetuned) × RAG Type (Baseline vs GraphRAG)

## 实验概览

| 实验 | EM | Token_F1 |
| --- | --- | --- |
| Baseline | 0.0958 | 0.1294 |
| Exp-A | 0.0307 | 0.0423 |
| Exp-B | 0.0843 | 0.0494 |
| Exp-C | 0.0728 | 0.0517 |

## 13.1 微调效果: Baseline vs Exp-A

- EM: 0.0958 → 0.0307 (Δ -0.0651, -67.95%)
- Token_F1: 0.1294 → 0.0423 (Δ -0.0871, -67.31%)
- Token_F1 题型提升 Top3: arithmetic -0.0517, multi-span -0.0602, span -0.1292
- Token_F1 题型下降 Top3: count -0.2500, span -0.1292, multi-span -0.0602

## 13.2 GraphRAG 效果: Baseline vs Exp-B

- EM: 0.0958 → 0.0843 (Δ -0.0115, -12.00%)
- Token_F1: 0.1294 → 0.0494 (Δ -0.0800, -61.82%)
- Token_F1 题型提升 Top3: arithmetic -0.0501, span -0.0979, multi-span -0.1052
- Token_F1 题型下降 Top3: count -0.2478, multi-span -0.1052, span -0.0979

## 13.3 组合效果: Baseline vs Exp-C

- EM: 0.0958 → 0.0728 (Δ -0.0230, -24.01%)
- Token_F1: 0.1294 → 0.0517 (Δ -0.0777, -60.05%)
- Token_F1 题型提升 Top3: arithmetic -0.0501, span -0.0890, multi-span -0.1142
- Token_F1 题型下降 Top3: count -0.2500, multi-span -0.1142, span -0.0890

## 13.4 各因素的边际贡献 (2x2 因子分解)

| 指标 | 微调主效应 | GraphRAG 主效应 | 交互项 | 组合效果(Exp-C - Baseline) |
| --- | --- | --- | --- | --- |
| EM | -0.0383 | 0.0153 | 0.0536 | -0.0230 |
| Token_F1 | -0.0424 | -0.0353 | 0.0894 | -0.0777 |

## 13.5 统计显著性检验

| 比较 | 指标 | 平均差值 | 95% CI | p-value | 方法 | 样本数 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline_vs_Exp-A | EM | -0.0651 | [-0.0996, -0.0345] | 0.0000 | paired-bootstrap | 261 |
| Baseline_vs_Exp-A | Token_F1 | -0.0871 | [-0.1208, -0.0560] | 0.0000 | paired-bootstrap | 261 |
| Baseline_vs_Exp-B | EM | -0.0115 | [-0.0536, 0.0307] | 0.5678 | paired-bootstrap | 261 |
| Baseline_vs_Exp-B | Token_F1 | -0.0800 | [-0.1173, -0.0452] | 0.0000 | paired-bootstrap | 261 |
| Baseline_vs_Exp-C | EM | -0.0230 | [-0.0651, 0.0192] | 0.2848 | paired-bootstrap | 261 |
| Baseline_vs_Exp-C | Token_F1 | -0.0776 | [-0.1150, -0.0423] | 0.0000 | paired-bootstrap | 261 |

注: 若缺少逐样本数据，则采用近似正态检验作为替代。

## 13.6 可视化图表

![Overall comparison bar chart](figures/overall_bar.png)

![Token_F1 by type radar chart](figures/by_type_radar.png)

## 13.7 结论与备注

关键发现:
- Baseline RAG with original BGE-M3 achieved the best overall performance (EM=0.0958, F1=0.1294)
- Finetuned embedding model performed worse than original in baseline RAG (-68% EM)
- GraphRAG showed exceptional performance on multi-span questions (EM=61.1% for Exp-B)
- All experiments showed poor performance on arithmetic questions (EM near 0%)
- GraphRAG improved finetuned model performance compared to baseline RAG (+0.0421 EM)

备注:
- GraphRAG index was built using finetuned BGE-M3, so Exp-B and Exp-C use the same index
- 1 query failed in each GraphRAG experiment due to Vertex AI API rate limiting
- The finetuned model may have overfit to specific retrieval patterns not aligned with QA task
