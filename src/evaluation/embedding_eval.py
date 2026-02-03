"""BGE-M3 嵌入模型独立评估脚本。

评估微调前后 BGE-M3 模型的检索性能，使用 Per-Query 候选池方式。
每个 query 独立排序其 1 正样本 + 8 负样本。

注意:
- 本脚本假设每个 query 仅有 1 个正样本 (pos[0])
- NDCG 计算基于单正样本假设 (IDCG=1)
- 如需支持多正样本，需修改 evaluate_model() 中的逻辑
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BASE_MODEL = "BAAI/bge-m3"
DEFAULT_FINETUNED_MODEL = str(PROJECT_ROOT / "models/bge-m3-finance")
DEFAULT_TEST_DATA = str(PROJECT_ROOT / "data/splits/test.jsonl")
DEFAULT_OUTPUT_DIR = str(PROJECT_ROOT / "results/embedding_eval")

MODES = ("dense", "sparse", "colbert", "hybrid")
METRIC_ORDER = [
    "MRR",
    "Recall@1",
    "Recall@3",
    "Recall@5",
    "NDCG@1",
    "NDCG@3",
    "NDCG@5",
    "Hit_Rate@1",
    "Precision@1",
    "Precision@3",
    "Precision@5",
    "Precision@10",
    "MAP",
]

logger = logging.getLogger(__name__)


@dataclass
class TestSample:
    """测试样本。"""
    query: str
    pos: list[str]
    neg: list[str]


@dataclass
class SampleResult:
    """单个样本的评估结果。"""
    query: str
    rank: int
    similarity_scores: list[float]


@dataclass
class EvalMetrics:
    """评估指标集合。"""
    mrr: float = 0.0
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    ndcg_at_1: float = 0.0
    ndcg_at_3: float = 0.0
    ndcg_at_5: float = 0.0
    hit_rate_at_1: float = 0.0
    precision_at_1: float = 0.0
    precision_at_3: float = 0.0
    precision_at_5: float = 0.0
    precision_at_10: float = 0.0
    map: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "MRR": self.mrr,
            "Recall@1": self.recall_at_1,
            "Recall@3": self.recall_at_3,
            "Recall@5": self.recall_at_5,
            "NDCG@1": self.ndcg_at_1,
            "NDCG@3": self.ndcg_at_3,
            "NDCG@5": self.ndcg_at_5,
            "Hit_Rate@1": self.hit_rate_at_1,
            "Precision@1": self.precision_at_1,
            "Precision@3": self.precision_at_3,
            "Precision@5": self.precision_at_5,
            "Precision@10": self.precision_at_10,
            "MAP": self.map,
        }


@dataclass
class ModelEvalResult:
    """模型评估结果。"""
    model_name: str
    mode: str
    metrics: EvalMetrics
    metadata: dict[str, Any] = field(default_factory=dict)
    sample_results: list[SampleResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "mode": self.mode,
            "metrics": self.metrics.to_dict(),
            "metadata": self.metadata,
            "samples": [
                {
                    "query": s.query,
                    "rank": s.rank,
                    "similarity_scores": s.similarity_scores,
                }
                for s in self.sample_results
            ],
        }


def setup_logging(output_dir: Path) -> None:
    """配置日志系统。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "evaluation.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def sanitize_model_name(model_name: str) -> str:
    """清理模型名称用于文件名。"""
    return model_name.replace("/", "_").replace(" ", "_")


def write_json(output_path: str | Path, payload: dict[str, Any]) -> None:
    """写入 JSON 文件。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def collect_metadata() -> dict[str, Any]:
    """收集环境元数据。"""
    metadata: dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
    }
    try:
        import FlagEmbedding
        metadata["flagembedding_version"] = getattr(
            FlagEmbedding, "__version__", "unknown"
        )
    except Exception as exc:
        metadata["flagembedding_version"] = "unknown"
        logger.warning("无法获取 FlagEmbedding 版本: %s", exc)

    try:
        import torch
        metadata["pytorch_version"] = torch.__version__
        metadata["cuda_version"] = torch.version.cuda
        metadata["cuda_available"] = torch.cuda.is_available()
    except Exception as exc:
        metadata["pytorch_version"] = "unknown"
        metadata["cuda_version"] = "unknown"
        metadata["cuda_available"] = False
        logger.warning("无法获取 PyTorch/CUDA 信息: %s", exc)

    return metadata


def parse_models(
    models_arg: str | None,
    model_path: str | None,
    eval_base: bool,
    base_model: str | None,
) -> list[str]:
    """解析模型列表。"""
    models: list[str] = []
    if models_arg:
        models = [m.strip() for m in models_arg.split(",") if m.strip()]
    elif model_path:
        models = [model_path]

    if eval_base and base_model:
        if base_model not in models:
            models.insert(0, base_model)

    return models


def load_test_data(path: str | Path) -> list[TestSample]:
    """加载测试数据。

    Args:
        path: test.jsonl 文件路径

    Returns:
        测试样本列表
    """
    samples = []
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            query = record.get("query", "")
            pos = record.get("pos", [])
            neg = record.get("neg", [])

            if not query or not pos or not neg:
                logger.warning("第 %s 行数据不完整，跳过", line_num)
                continue

            samples.append(TestSample(query=query, pos=pos, neg=neg))

    logger.info("加载 %s 个测试样本", len(samples))
    return samples


def load_bge_m3_model(model_path: str, use_fp16: bool = True):
    """加载 BGE-M3 模型。

    Args:
        model_path: 模型路径或 HuggingFace 模型名
        use_fp16: 是否使用 FP16

    Returns:
        BGEM3FlagModel 实例
    """
    from FlagEmbedding import BGEM3FlagModel

    logger.info("加载模型: %s", model_path)
    model = BGEM3FlagModel(model_path, use_fp16=use_fp16)
    return model


def _prepare_dense_embeddings(
    embeddings: Any,
    normalize: bool = True,
) -> np.ndarray:
    """准备 dense 嵌入向量。"""
    if hasattr(embeddings, "cpu"):
        embeddings = embeddings.cpu().numpy()
    elif not isinstance(embeddings, np.ndarray):
        embeddings = np.array(embeddings)

    embeddings = np.atleast_2d(embeddings)

    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings.astype(np.float32)


def encode_dense(
    model,
    texts: list[str],
    batch_size: int = 32,
    normalize: bool = True,
) -> np.ndarray:
    """编码文本为 Dense 向量。

    Args:
        model: BGEM3FlagModel 实例
        texts: 待编码文本列表
        batch_size: 批次大小
        normalize: 是否 L2 归一化

    Returns:
        嵌入向量矩阵 [N, D]
    """
    try:
        result = model.encode(
            texts,
            batch_size=batch_size,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
    except Exception as exc:
        logger.exception("Dense 编码失败: %s", exc)
        raise

    return _prepare_dense_embeddings(result["dense_vecs"], normalize)


def encode_sparse(
    model,
    texts: list[str],
    batch_size: int = 32,
) -> Any:
    """编码文本为 Sparse 表示。"""
    try:
        result = model.encode(
            texts,
            batch_size=batch_size,
            return_dense=False,
            return_sparse=True,
            return_colbert_vecs=False,
        )
    except Exception as exc:
        logger.exception("Sparse 编码失败: %s", exc)
        raise

    return result["lexical_weights"]


def encode_colbert(
    model,
    texts: list[str],
    batch_size: int = 32,
) -> Any:
    """编码文本为 ColBERT 表示。"""
    try:
        result = model.encode(
            texts,
            batch_size=batch_size,
            return_dense=False,
            return_sparse=False,
            return_colbert_vecs=True,
        )
    except Exception as exc:
        logger.exception("ColBERT 编码失败: %s", exc)
        raise

    return result["colbert_vecs"]


def encode_hybrid(
    model,
    texts: list[str],
    batch_size: int = 32,
    normalize: bool = True,
) -> tuple[np.ndarray, Any, Any]:
    """同时编码 Dense/Sparse/ColBERT。"""
    try:
        result = model.encode(
            texts,
            batch_size=batch_size,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=True,
        )
    except Exception as exc:
        logger.exception("Hybrid 编码失败: %s", exc)
        raise

    dense_vecs = _prepare_dense_embeddings(result["dense_vecs"], normalize)
    return dense_vecs, result["lexical_weights"], result["colbert_vecs"]


    return dense_vecs, result["lexical_weights"], result["colbert_vecs"]


def compute_rank(similarity_scores: np.ndarray, pos_index: int = 0) -> int:
    """计算正样本在排序后的排名（1-based）。

    Args:
        similarity_scores: 相似度分数数组
        pos_index: 正样本索引

    Returns:
        正样本排名 (1-based)
    """
    sorted_indices = np.argsort(-similarity_scores)
    rank = np.where(sorted_indices == pos_index)[0][0] + 1
    return int(rank)


def compute_dcg(rank: int) -> float:
    """计算单个相关文档的 DCG 值。"""
    if rank < 1:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def compute_precision_at_k(rank: int, k: int) -> float:
    """计算 Precision@K。"""
    if k <= 0:
        return 0.0
    return 1.0 / k if rank <= k else 0.0


def compute_map(ranks: list[int]) -> float:
    """计算 Mean Average Precision。"""
    if not ranks:
        return 0.0
    return sum(1.0 / rank for rank in ranks if rank > 0) / len(ranks)


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-Max 归一化分数到 [0, 1]。"""
    scores = np.array(scores, dtype=np.float32)
    min_score = float(np.min(scores))
    max_score = float(np.max(scores))
    if max_score - min_score < 1e-12:
        return np.zeros_like(scores)
    return (scores - min_score) / (max_score - min_score)


def compute_hybrid_scores(
    dense_scores: np.ndarray,
    sparse_scores: np.ndarray,
    colbert_scores: np.ndarray,
) -> np.ndarray:
    """计算混合检索分数。"""
    dense_norm = normalize_scores(dense_scores)
    sparse_norm = normalize_scores(sparse_scores)
    colbert_norm = normalize_scores(colbert_scores)
    return (dense_norm + sparse_norm + colbert_norm) / 3.0


def sanitize_scores(scores: np.ndarray, context: str) -> np.ndarray:
    """清理分数，处理 NaN/Inf。"""
    scores = np.array(scores, dtype=np.float32).flatten()
    if scores.size == 0:
        logger.warning("相似度分数为空: %s", context)
        return scores
    if not np.all(np.isfinite(scores)):
        logger.warning("检测到 NaN/Inf 分数: %s，已替换为 0", context)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return scores


def compute_dense_scores(
    query_emb: np.ndarray,
    candidate_embs: np.ndarray,
) -> np.ndarray:
    """计算 dense 相似度分数。"""
    return (candidate_embs @ query_emb.T).flatten()


def compute_sparse_scores(model, query_sparse: Any, candidate_sparse: Any) -> np.ndarray:
    """计算 sparse 相似度分数。"""
    query_input = query_sparse
    if isinstance(query_sparse, list) and len(query_sparse) == 1:
        query_input = query_sparse[0]

    # 计算每个候选文档的分数
    scores = []
    for candidate in candidate_sparse:
        score = model.compute_lexical_matching_score(query_input, candidate)
        scores.append(float(score))

    return np.array(scores, dtype=np.float32)


def compute_colbert_scores(
    model,
    query_colbert_vecs: Any,
    candidate_colbert_vecs: Any,
) -> np.ndarray:
    """计算 colbert 相似度分数。"""
    # 提取查询向量（如果是列表，取第一个）
    query_vec = query_colbert_vecs[0] if isinstance(query_colbert_vecs, list) else query_colbert_vecs

    # 计算每个候选文档的分数
    scores = []
    for candidate_vec in candidate_colbert_vecs:
        score = model.colbert_score(query_vec, candidate_vec)
        scores.append(float(score))

    return np.array(scores, dtype=np.float32)


def evaluate_model(
    model,
    model_name: str,
    samples: list[TestSample],
    batch_size: int = 32,
    mode: str = "dense",
    metadata: dict[str, Any] | None = None,
) -> ModelEvalResult:
    """评估单个模型。

    Args:
        model: BGEM3FlagModel 实例
        model_name: 模型名称
        samples: 测试样本列表
        batch_size: 编码批次大小
        mode: 评估模式
        metadata: 元数据

    Returns:
        模型评估结果
    """
    if not samples:
        return ModelEvalResult(
            model_name=model_name,
            mode=mode,
            metrics=EvalMetrics(),
            metadata=metadata or {},
            sample_results=[],
        )

    if mode not in MODES:
        raise ValueError(f"不支持的模式: {mode}")

    mrr_sum = 0.0
    ranks: list[int] = []
    recall_counts = {1: 0, 3: 0, 5: 0}
    ndcg_sums = {1: 0.0, 3: 0.0, 5: 0.0}
    precision_sums = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0}
    sample_results = []

    for sample in tqdm(samples, desc=f"评估 {model_name} ({mode})", unit="sample"):
        candidates = [sample.pos[0]] + sample.neg

        if mode == "dense":
            query_emb = encode_dense(model, [sample.query], batch_size=batch_size)
            candidate_embs = encode_dense(model, candidates, batch_size=batch_size)
            similarities = compute_dense_scores(query_emb, candidate_embs)
        elif mode == "sparse":
            query_sparse = encode_sparse(model, [sample.query], batch_size=batch_size)
            candidate_sparse = encode_sparse(model, candidates, batch_size=batch_size)
            similarities = compute_sparse_scores(model, query_sparse, candidate_sparse)
        elif mode == "colbert":
            query_colbert = encode_colbert(model, [sample.query], batch_size=batch_size)
            candidate_colbert = encode_colbert(model, candidates, batch_size=batch_size)
            similarities = compute_colbert_scores(model, query_colbert, candidate_colbert)
        else:
            query_dense, query_sparse, query_colbert = encode_hybrid(
                model, [sample.query], batch_size=batch_size
            )
            candidate_dense, candidate_sparse, candidate_colbert = encode_hybrid(
                model, candidates, batch_size=batch_size
            )
            dense_scores = compute_dense_scores(query_dense, candidate_dense)
            sparse_scores = compute_sparse_scores(model, query_sparse, candidate_sparse)
            colbert_scores = compute_colbert_scores(model, query_colbert, candidate_colbert)
            similarities = compute_hybrid_scores(dense_scores, sparse_scores, colbert_scores)

        similarities = sanitize_scores(similarities, f"{model_name}-{mode}")

        rank = compute_rank(similarities, pos_index=0)
        ranks.append(rank)

        mrr_sum += 1.0 / rank

        for k in [1, 3, 5]:
            if rank <= k:
                recall_counts[k] += 1
                ndcg_sums[k] += compute_dcg(rank)

        for k in [1, 3, 5, 10]:
            precision_sums[k] += compute_precision_at_k(rank, k)

        sample_results.append(SampleResult(
            query=sample.query,
            rank=rank,
            similarity_scores=similarities.tolist(),
        ))

    n = len(samples)
    metrics = EvalMetrics(
        mrr=mrr_sum / n,
        recall_at_1=recall_counts[1] / n,
        recall_at_3=recall_counts[3] / n,
        recall_at_5=recall_counts[5] / n,
        ndcg_at_1=ndcg_sums[1] / n,
        ndcg_at_3=ndcg_sums[3] / n,
        ndcg_at_5=ndcg_sums[5] / n,
        hit_rate_at_1=recall_counts[1] / n,
        precision_at_1=precision_sums[1] / n,
        precision_at_3=precision_sums[3] / n,
        precision_at_5=precision_sums[5] / n,
        precision_at_10=precision_sums[10] / n,
        map=compute_map(ranks),
    )

    return ModelEvalResult(
        model_name=model_name,
        mode=mode,
        metrics=metrics,
        metadata=metadata or {},
        sample_results=sample_results,
    )


def save_result(result: ModelEvalResult, output_dir: str | Path) -> Path:
    """保存评估结果到 JSON 文件。"""
    output_dir = Path(output_dir)
    output_path = (
        output_dir
        / result.mode
        / f"{sanitize_model_name(result.model_name)}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)

    logger.info("结果已保存: %s", output_path)
    return output_path


def print_metrics(result: ModelEvalResult) -> None:
    """打印评估指标。"""
    print(f"\n{'='*50}")
    print(f"模型: {result.model_name} | 模式: {result.mode}")
    print(f"{'='*50}")
    for name, value in result.metrics.to_dict().items():
        print(f"  {name}: {value:.4f}")


def write_summary_csv(results: list[ModelEvalResult], output_path: str | Path) -> None:
    """写入 CSV 汇总表。"""
    if not results:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["model_name", "mode"] + METRIC_ORDER
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {
                "model_name": result.model_name,
                "mode": result.mode,
            }
            row.update(result.metrics.to_dict())
            writer.writerow(row)
    logger.info("CSV 汇总已保存: %s", output_path)


def write_summary_md(results: list[ModelEvalResult], output_path: str | Path) -> None:
    """写入 Markdown 汇总报告。"""
    if not results:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["model_name", "mode"] + METRIC_ORDER
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for result in results:
        metrics = result.metrics.to_dict()
        row = [result.model_name, result.mode]
        row.extend(f"{metrics.get(k, 0.0):.4f}" for k in METRIC_ORDER)
        lines.append("| " + " | ".join(row) + " |")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Markdown 汇总已保存: %s", output_path)


def plot_metrics_comparison(
    results: list[ModelEvalResult],
    output_dir: str | Path,
) -> None:
    """生成指标对比柱状图。"""
    if not results:
        return
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except Exception as exc:
        logger.warning("无法生成图表: %s", exc)
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_to_plot = ["MRR", "Recall@1", "Recall@3", "NDCG@3", "MAP"]
    models = sorted({sanitize_model_name(r.model_name) for r in results})
    modes = sorted({r.mode for r in results})

    if not models or not modes:
        return

    sns.set_theme(style="whitegrid")
    colors = sns.color_palette("tab10", n_colors=len(modes))
    mode_colors = dict(zip(modes, colors))

    fig, axes = plt.subplots(
        len(metrics_to_plot),
        1,
        figsize=(max(8, len(models) * 1.3), 3 * len(metrics_to_plot)),
        constrained_layout=True,
    )
    if len(metrics_to_plot) == 1:
        axes = [axes]

    x = np.arange(len(models))
    bar_width = 0.8 / max(1, len(modes))

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        for m_idx, mode in enumerate(modes):
            values = []
            for model in models:
                value = next(
                    (
                        r.metrics.to_dict().get(metric, 0.0)
                        for r in results
                        if r.mode == mode
                        and sanitize_model_name(r.model_name) == model
                    ),
                    0.0,
                )
                values.append(value)
            offset = (m_idx - (len(modes) - 1) / 2) * bar_width
            ax.bar(
                x + offset,
                values,
                bar_width,
                label=mode,
                color=mode_colors[mode],
            )
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_ylim(0.0, 1.0)
        ax.legend()

    fig_path = output_dir / "metrics_comparison.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    logger.info("指标对比图已保存: %s", fig_path)


def plot_mode_comparison(
    results: list[ModelEvalResult],
    output_dir: str | Path,
) -> None:
    """生成模式对比雷达图。"""
    if not results:
        return
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except Exception as exc:
        logger.warning("无法生成雷达图: %s", exc)
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = ["MRR", "Recall@1", "Recall@3", "NDCG@3", "MAP"]
    modes = sorted({r.mode for r in results})
    if not modes:
        return

    sns.set_theme(style="whitegrid")
    averages: dict[str, list[float]] = {}
    for mode in modes:
        values = []
        for metric in metrics:
            metric_values = [
                r.metrics.to_dict().get(metric, 0.0)
                for r in results
                if r.mode == mode
            ]
            values.append(
                float(np.mean(metric_values)) if metric_values else 0.0
            )
        averages[mode] = values

    angles = np.linspace(0, 2 * math.pi, len(metrics), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, polar=True)

    # 定义每个模式的样式
    mode_styles = {
        'dense': {'color': '#ff7f0e', 'linestyle': '--', 'linewidth': 2.5, 'label': 'dense'},
        'colbert': {'color': '#1f77b4', 'linestyle': '-', 'linewidth': 3.0, 'label': 'colbert'},
        'hybrid': {'color': '#2ca02c', 'linestyle': '-.', 'linewidth': 2.5, 'label': 'hybrid'},
        'sparse': {'color': '#d62728', 'linestyle': ':', 'linewidth': 2.5, 'label': 'sparse'},
    }

    # 按照从小到大的顺序绘制，确保较大的值不会完全覆盖较小的值
    mode_order = ['dense', 'colbert', 'hybrid', 'sparse']

    for mode in mode_order:
        if mode not in modes:
            continue
        style = mode_styles[mode]
        values = averages[mode] + averages[mode][:1]
        ax.plot(
            angles,
            values,
            label=style['label'],
            linewidth=style['linewidth'],
            color=style['color'],
            linestyle=style['linestyle'],
            marker='o',
            markersize=6,
            alpha=0.9
        )
        ax.fill(angles, values, alpha=0.08, color=style['color'])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, size=12, weight='bold')
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=10)
    ax.grid(True, linestyle='--', alpha=0.7)

    # 将图例放在图像内部右上角，使用更大的字体
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1.15), fontsize=12, framealpha=0.95)

    # 调整布局以确保图例不被截断
    plt.tight_layout()

    fig_path = output_dir / "mode_comparison.png"
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    logger.info("模式对比图已保存: %s", fig_path)


def main():
    parser = argparse.ArgumentParser(
        description="BGE-M3 嵌入模型检索性能评估"
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_FINETUNED_MODEL,
        help="待评估的微调模型路径",
    )
    parser.add_argument(
        "--models",
        default="",
        help="逗号分隔的模型路径列表",
    )
    parser.add_argument(
        "--mode",
        default="dense",
        choices=["dense", "sparse", "colbert", "hybrid", "all"],
        help="评估模式",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="基线模型路径或名称",
    )
    parser.add_argument(
        "--test-data",
        default=DEFAULT_TEST_DATA,
        help="测试数据路径 (test.jsonl)",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="编码批次大小",
    )
    parser.add_argument(
        "--eval-base",
        action="store_true",
        help="是否同时评估基线模型",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="禁用 FP16",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    setup_logging(output_dir)

    samples = load_test_data(args.test_data)
    if not samples:
        logger.error("没有加载到测试样本")
        return

    use_fp16 = not args.no_fp16
    metadata = collect_metadata()
    config = {
        "mode": args.mode,
        "models": args.models,
        "model_path": args.model_path,
        "base_model": args.base_model,
        "test_data": args.test_data,
        "batch_size": args.batch_size,
        "use_fp16": use_fp16,
        "eval_base": args.eval_base,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "metadata.json", metadata)
    write_json(output_dir / "config.json", config)

    modes = list(MODES) if args.mode == "all" else [args.mode]
    models = parse_models(
        args.models,
        args.model_path,
        args.eval_base,
        args.base_model,
    )
    if not models:
        logger.error("未提供可评估的模型")
        return

    results: list[ModelEvalResult] = []
    for model_path in models:
        model = load_bge_m3_model(model_path, use_fp16=use_fp16)
        for mode in modes:
            result = evaluate_model(
                model,
                model_path,
                samples,
                batch_size=args.batch_size,
                mode=mode,
                metadata=metadata,
            )
            print_metrics(result)
            save_result(result, output_dir)
            results.append(result)
        del model

    write_summary_csv(results, output_dir / "summary.csv")
    write_summary_md(results, output_dir / "summary.md")
    plot_dir = output_dir / "plots"
    plot_metrics_comparison(results, plot_dir)
    plot_mode_comparison(results, plot_dir)

    logger.info("评估完成，结果保存在: %s", output_dir)


if __name__ == "__main__":
    main()
