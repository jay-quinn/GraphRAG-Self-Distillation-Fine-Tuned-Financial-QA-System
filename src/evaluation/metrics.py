"""评估指标计算模块。

支持 MRR、Recall@K、NDCG@K、Hit Rate@1 等检索指标的计算。
假设单正样本场景（每个 query 对应 1 个正样本）。

Rank 约定:
- rank >= 1: 有效排名 (1-based)
- rank <= 0: 视为未召回，对应指标贡献为 0
"""
from __future__ import annotations

import math
import string
from collections import Counter
from collections.abc import Sequence


def _dcg(rank: int) -> float:
    """计算单个相关文档的 DCG 值（IDCG=1 归一化后等于 NDCG）。"""
    if rank < 1:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def mrr_single(rank: int) -> float:
    """计算单样本 MRR 值。"""
    return 1.0 / rank if rank >= 1 else 0.0


def mrr(ranks: Sequence[int]) -> float:
    """计算批量 MRR (Mean Reciprocal Rank)。"""
    if len(ranks) == 0:
        return 0.0
    return sum(mrr_single(r) for r in ranks) / len(ranks)


def recall_at_k_single(rank: int, k: int) -> float:
    """计算单样本 Recall@K。"""
    return 1.0 if 1 <= rank <= k else 0.0


def recall_at_k(ranks: Sequence[int], k: int) -> float:
    """计算批量 Recall@K。"""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if len(ranks) == 0:
        return 0.0
    return sum(recall_at_k_single(r, k) for r in ranks) / len(ranks)


def ndcg_at_k_single(rank: int, k: int) -> float:
    """计算单样本 NDCG@K（单正样本场景）。"""
    if rank < 1 or rank > k:
        return 0.0
    return _dcg(rank)


def ndcg_at_k(ranks: Sequence[int], k: int) -> float:
    """计算批量 NDCG@K（单正样本场景）。"""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if len(ranks) == 0:
        return 0.0
    return sum(ndcg_at_k_single(r, k) for r in ranks) / len(ranks)


def hit_rate_at_1_single(rank: int) -> float:
    """计算单样本 Hit Rate@1。"""
    return 1.0 if rank == 1 else 0.0


def hit_rate_at_1(ranks: Sequence[int]) -> float:
    """计算批量 Hit Rate@1。"""
    if len(ranks) == 0:
        return 0.0
    return sum(hit_rate_at_1_single(r) for r in ranks) / len(ranks)


def compute_all_metrics(
    ranks: Sequence[int],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """计算所有评估指标。

    Args:
        ranks: 各样本正样本排名列表 (1-based)
        k_values: 需要计算的 K 值列表

    Returns:
        包含所有指标的字典
    """
    metrics = {"MRR": mrr(ranks), "Hit_Rate@1": hit_rate_at_1(ranks)}

    for k in k_values:
        metrics[f"Recall@{k}"] = recall_at_k(ranks, k)
        metrics[f"NDCG@{k}"] = ndcg_at_k(ranks, k)

    return metrics


# ============================================================
# 端到端问答指标
# ============================================================


def normalize_answer(text: str) -> str:
    """规范化答案文本（小写、去 ASCII 标点、去多余空格）。

    Note: 仅处理 ASCII 标点，适用于英文文本。
    """
    lowered = text.lower()
    no_punct = "".join(ch for ch in lowered if ch not in string.punctuation)
    return " ".join(no_punct.split())


def exact_match(prediction: str, ground_truth: str) -> float:
    """计算 EM 分数（0 或 1）。"""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def token_f1(prediction: str, ground_truth: str) -> float:
    """计算 Token F1 分数。"""
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return 0.0

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_qa_metrics(
    predictions: list[str], ground_truths: list[str]
) -> dict[str, float]:
    """批量计算 QA 指标。"""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions 和 ground_truths 长度必须相同")
    if len(predictions) == 0:
        return {"EM": 0.0, "Token_F1": 0.0}

    em_sum = sum(exact_match(p, g) for p, g in zip(predictions, ground_truths))
    f1_sum = sum(token_f1(p, g) for p, g in zip(predictions, ground_truths))
    n = len(predictions)

    return {"EM": em_sum / n, "Token_F1": f1_sum / n}
