"""Paired Bootstrap 显著性检验模块。

用于比较两个嵌入模型的检索性能差异是否具有统计显著性。
"""
from __future__ import annotations

import random
from collections.abc import Sequence

from .metrics import compute_all_metrics


def _percentile(sorted_values: Sequence[float], p: float) -> float:
    """计算已排序序列的分位数（线性插值）。"""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("sorted_values must be non-empty")
    if p <= 0.0:
        return float(sorted_values[0])
    if p >= 1.0:
        return float(sorted_values[-1])

    idx = p * (n - 1)
    lo, hi = int(idx), int(idx) + 1
    if hi >= n:
        return float(sorted_values[-1])
    frac = idx - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def _two_sided_pvalue(diffs: Sequence[float]) -> float:
    """计算双侧 p 值（基于差异分布与 0 的关系）。

    使用严格不等式避免零值被两侧重复计数。
    """
    if len(diffs) == 0:
        raise ValueError("diffs must be non-empty")
    n = len(diffs)
    pos_count = sum(1 for d in diffs if d > 0)
    neg_count = sum(1 for d in diffs if d < 0)
    zero_count = n - pos_count - neg_count
    # mid-p 方法：零值各半分配到两侧
    pos_ratio = (pos_count + zero_count / 2) / n
    neg_ratio = (neg_count + zero_count / 2) / n
    return min(1.0, 2 * min(pos_ratio, neg_ratio))


def paired_bootstrap_test(
    original_ranks: Sequence[int],
    finetuned_ranks: Sequence[int],
    k_values: Sequence[int] = (1, 3, 5),
    n_bootstrap: int = 1000,
    seed: int | None = 42,
) -> dict:
    """Paired Bootstrap 显著性检验。

    Args:
        original_ranks: 原始模型的正样本排名列表
        finetuned_ranks: 微调模型的正样本排名列表
        k_values: Recall@K 和 NDCG@K 的 K 值
        n_bootstrap: Bootstrap 重采样次数
        seed: 随机种子（可复现）

    Returns:
        {
            "original": 原始模型指标 dict,
            "finetuned": 微调模型指标 dict,
            "difference": 差异值 dict (finetuned - original),
            "ci95": {metric: [lower, upper]},
            "p_value": {metric: p}
        }
    """
    if len(original_ranks) != len(finetuned_ranks):
        raise ValueError("两组 ranks 长度必须相同")
    if len(original_ranks) == 0:
        raise ValueError("ranks 不能为空")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")

    original_metrics = compute_all_metrics(original_ranks, k_values)
    finetuned_metrics = compute_all_metrics(finetuned_ranks, k_values)
    diff_metrics = {
        k: finetuned_metrics[k] - original_metrics[k] for k in original_metrics
    }

    diff_samples: dict[str, list[float]] = {k: [] for k in original_metrics}
    rng = random.Random(seed)
    n = len(original_ranks)

    for _ in range(n_bootstrap):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_orig = [original_ranks[i] for i in indices]
        sample_fine = [finetuned_ranks[i] for i in indices]

        orig_m = compute_all_metrics(sample_orig, k_values)
        fine_m = compute_all_metrics(sample_fine, k_values)

        for key in diff_samples:
            diff_samples[key].append(fine_m[key] - orig_m[key])

    ci95: dict[str, list[float]] = {}
    p_values: dict[str, float] = {}

    for key, diffs in diff_samples.items():
        sorted_diffs = sorted(diffs)
        ci95[key] = [_percentile(sorted_diffs, 0.025), _percentile(sorted_diffs, 0.975)]
        p_values[key] = _two_sided_pvalue(diffs)

    return {
        "original": original_metrics,
        "finetuned": finetuned_metrics,
        "difference": diff_metrics,
        "ci95": ci95,
        "p_value": p_values,
    }
