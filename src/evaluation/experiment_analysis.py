"""Generate statistical analysis report and figures for experiment comparisons."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EXPERIMENT_ORDER = ["Baseline", "Exp-A", "Exp-B", "Exp-C"]
METRICS = ["EM", "Token_F1"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对照实验统计分析与可视化")
    parser.add_argument(
        "--summary",
        default="results/experiments/summary.json",
        help="summary.json 路径",
    )
    parser.add_argument(
        "--experiment-dir",
        default="results/experiments",
        help="实验结果目录（含 Baseline.json 等）",
    )
    parser.add_argument(
        "--output-report",
        default="results/experiments/analysis_report.md",
        help="输出 Markdown 报告路径",
    )
    parser.add_argument(
        "--output-figures",
        default="results/experiments/figures",
        help="输出图表目录",
    )
    parser.add_argument("--n-bootstrap", type=int, default=5000, help="Bootstrap 次数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def format_float(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def format_percent(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def get_overall(summary: dict[str, Any], exp_name: str) -> dict[str, Any]:
    return summary["experiments"][exp_name]["overall"]


def get_by_type(summary: dict[str, Any], exp_name: str) -> dict[str, Any]:
    return summary["experiments"][exp_name].get("by_type", {})


def compute_delta(base: float, other: float) -> dict[str, float]:
    delta = other - base
    relative = delta / base if base != 0 else 0.0
    return {"delta": delta, "relative": relative}


def summarize_by_type_changes(
    base_types: dict[str, Any],
    other_types: dict[str, Any],
    metric: str,
    top_k: int = 3,
) -> dict[str, list[tuple[str, float]]]:
    keys = sorted(set(base_types) | set(other_types))
    deltas: list[tuple[str, float]] = []
    for key in keys:
        base_val = base_types.get(key, {}).get(metric, 0.0)
        other_val = other_types.get(key, {}).get(metric, 0.0)
        deltas.append((key, other_val - base_val))
    positives = sorted(deltas, key=lambda x: x[1], reverse=True)[:top_k]
    negatives = sorted(deltas, key=lambda x: x[1])[:top_k]
    return {"positives": positives, "negatives": negatives}


def load_experiment_samples(exp_dir: Path, exp_name: str) -> list[dict[str, Any]] | None:
    path = exp_dir / f"{exp_name}.json"
    if not path.exists():
        return None
    payload = load_json(path)
    samples = payload.get("samples", [])
    if not samples:
        return None
    return samples


def pair_samples(
    base_samples: list[dict[str, Any]],
    other_samples: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if len(base_samples) == len(other_samples):
        if all(b.get("query") == o.get("query") for b, o in zip(base_samples, other_samples)):
            return list(zip(base_samples, other_samples))
    other_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in other_samples:
        other_map[sample.get("query", "")].append(sample)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sample in base_samples:
        query = sample.get("query", "")
        if other_map[query]:
            pairs.append((sample, other_map[query].pop(0)))
    return pairs


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    if p <= 0:
        return float(sorted_values[0])
    if p >= 1:
        return float(sorted_values[-1])
    idx = p * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def two_sided_pvalue(values: list[float]) -> float:
    n = len(values)
    pos = sum(1 for v in values if v > 0)
    neg = sum(1 for v in values if v < 0)
    zero = n - pos - neg
    pos_ratio = (pos + zero / 2) / n
    neg_ratio = (neg + zero / 2) / n
    return min(1.0, 2 * min(pos_ratio, neg_ratio))


def paired_bootstrap(
    diffs: list[float],
    n_bootstrap: int,
    seed: int,
) -> dict[str, float | tuple[float, float]]:
    if not diffs:
        raise ValueError("diffs must be non-empty")
    rng = random.Random(seed)
    n = len(diffs)
    means: list[float] = []
    for _ in range(n_bootstrap):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    ci = (percentile(means, 0.025), percentile(means, 0.975))
    return {
        "mean_diff": sum(diffs) / n,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "p_value": two_sided_pvalue(means),
    }


def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2)))


def two_proportion_z_test(p1: float, n1: int, p2: float, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return float("nan")
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    denom = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if denom == 0:
        return float("nan")
    z = (p2 - p1) / denom
    return 2 * (1 - normal_cdf(abs(z)))


def approx_mean_test(p1: float, n1: int, p2: float, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return float("nan")
    var1 = p1 * (1 - p1)
    var2 = p2 * (1 - p2)
    denom = math.sqrt(var1 / n1 + var2 / n2)
    if denom == 0:
        return float("nan")
    z = (p2 - p1) / denom
    return 2 * (1 - normal_cdf(abs(z)))


def compute_significance(
    summary: dict[str, Any],
    exp_dir: Path,
    base_name: str,
    other_name: str,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    base_samples = load_experiment_samples(exp_dir, base_name)
    other_samples = load_experiment_samples(exp_dir, other_name)
    if base_samples and other_samples:
        pairs = pair_samples(base_samples, other_samples)
        if pairs:
            metrics: dict[str, Any] = {}
            for metric in METRICS:
                key = "em" if metric == "EM" else "token_f1"
                diffs = [
                    float(o.get(key, 0.0)) - float(b.get(key, 0.0))
                    for b, o in pairs
                ]
                metrics[metric] = paired_bootstrap(diffs, n_bootstrap, seed)
                metrics[metric]["n"] = len(pairs)
            return {"method": "paired-bootstrap", "metrics": metrics}

    base_overall = get_overall(summary, base_name)
    other_overall = get_overall(summary, other_name)
    n = int(base_overall.get("num_samples") or summary["experiment_summary"]["test_samples"])
    em_p = float(base_overall.get("EM", 0.0))
    em_q = float(other_overall.get("EM", 0.0))
    f1_p = float(base_overall.get("Token_F1", 0.0))
    f1_q = float(other_overall.get("Token_F1", 0.0))
    em_pvalue = two_proportion_z_test(em_p, n, em_q, n)
    f1_pvalue = approx_mean_test(f1_p, n, f1_q, n)
    return {
        "method": "approximate-normal",
        "metrics": {
            "EM": {"mean_diff": em_q - em_p, "p_value": em_pvalue, "n": n},
            "Token_F1": {"mean_diff": f1_q - f1_p, "p_value": f1_pvalue, "n": n},
        },
    }


def generate_bar_chart(summary: dict[str, Any], output_dir: Path) -> Path:
    experiments = EXPERIMENT_ORDER
    em_values = [get_overall(summary, name).get("EM", 0.0) for name in experiments]
    f1_values = [get_overall(summary, name).get("Token_F1", 0.0) for name in experiments]

    x = np.arange(len(experiments))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - width / 2, em_values, width, label="EM")
    ax.bar(x + width / 2, f1_values, width, label="Token_F1")
    ax.set_xticks(x)
    ax.set_xticklabels(experiments)
    ax.set_ylim(0, max(max(em_values), max(f1_values)) * 1.2 + 0.02)
    ax.set_ylabel("Score")
    ax.set_title("Overall Performance Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    output_path = output_dir / "overall_bar.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def generate_radar_chart(summary: dict[str, Any], output_dir: Path) -> Path:
    experiments = EXPERIMENT_ORDER
    by_type_all = {name: get_by_type(summary, name) for name in experiments}
    types = sorted({t for data in by_type_all.values() for t in data.keys()})
    if not types:
        raise ValueError("No by_type data available for radar chart")

    angles = np.linspace(0, 2 * math.pi, len(types), endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])

    fig, ax = plt.subplots(figsize=(6.8, 6.8), subplot_kw={"polar": True})
    max_value = 0.0
    for name in experiments:
        values = [by_type_all[name].get(t, {}).get("Token_F1", 0.0) for t in types]
        values = np.array(values + [values[0]])
        max_value = max(max_value, float(values.max()))
        ax.plot(angles, values, label=name)
        ax.fill(angles, values, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(types)
    ax.set_yticklabels([])
    ax.set_ylim(0, max(0.2, max_value * 1.2))
    ax.set_title("Token_F1 by Question Type")
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    fig.tight_layout()

    output_path = output_dir / "by_type_radar.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def build_report(
    summary: dict[str, Any],
    significance: dict[str, Any],
    bar_path: Path,
    radar_path: Path,
    output_report: Path,
) -> str:
    exp_summary = summary.get("experiment_summary", {})
    description = exp_summary.get("description", "")
    test_samples = exp_summary.get("test_samples", "")
    date = exp_summary.get("date", "")

    lines: list[str] = []
    lines.append("# 对照实验分析报告")
    lines.append("")
    lines.append(f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 数据日期: {date}")
    lines.append(f"- 样本数量: {test_samples}")
    lines.append(f"- 实验描述: {description}")
    lines.append("")
    lines.append("## 实验概览")
    lines.append("")
    lines.append("| 实验 | EM | Token_F1 |")
    lines.append("| --- | --- | --- |")
    for name in EXPERIMENT_ORDER:
        overall = get_overall(summary, name)
        lines.append(
            f"| {name} | {format_float(overall.get('EM', 0.0))} | {format_float(overall.get('Token_F1', 0.0))} |"
        )
    lines.append("")

    comparisons = [
        ("13.1 微调效果: Baseline vs Exp-A", "Baseline", "Exp-A"),
        ("13.2 GraphRAG 效果: Baseline vs Exp-B", "Baseline", "Exp-B"),
        ("13.3 组合效果: Baseline vs Exp-C", "Baseline", "Exp-C"),
    ]

    for title, base, other in comparisons:
        base_overall = get_overall(summary, base)
        other_overall = get_overall(summary, other)
        em_delta = compute_delta(base_overall.get("EM", 0.0), other_overall.get("EM", 0.0))
        f1_delta = compute_delta(
            base_overall.get("Token_F1", 0.0), other_overall.get("Token_F1", 0.0)
        )
        type_changes = summarize_by_type_changes(
            get_by_type(summary, base),
            get_by_type(summary, other),
            "Token_F1",
            top_k=3,
        )
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            f"- EM: {format_float(base_overall.get('EM', 0.0))} → {format_float(other_overall.get('EM', 0.0))} "
            f"(Δ {format_float(em_delta['delta'])}, {format_percent(em_delta['relative'])})"
        )
        lines.append(
            f"- Token_F1: {format_float(base_overall.get('Token_F1', 0.0))} → {format_float(other_overall.get('Token_F1', 0.0))} "
            f"(Δ {format_float(f1_delta['delta'])}, {format_percent(f1_delta['relative'])})"
        )
        positives = ", ".join(
            f"{name} {format_float(delta)}" for name, delta in type_changes["positives"]
        )
        negatives = ", ".join(
            f"{name} {format_float(delta)}" for name, delta in type_changes["negatives"]
        )
        lines.append(f"- Token_F1 题型提升 Top3: {positives if positives else 'N/A'}")
        lines.append(f"- Token_F1 题型下降 Top3: {negatives if negatives else 'N/A'}")
        lines.append("")

    lines.append("## 13.4 各因素的边际贡献 (2x2 因子分解)")
    lines.append("")
    base = get_overall(summary, "Baseline")
    exp_a = get_overall(summary, "Exp-A")
    exp_b = get_overall(summary, "Exp-B")
    exp_c = get_overall(summary, "Exp-C")
    rows = []
    for metric in METRICS:
        base_val = base.get(metric, 0.0)
        a_val = exp_a.get(metric, 0.0)
        b_val = exp_b.get(metric, 0.0)
        c_val = exp_c.get(metric, 0.0)
        finetune_main = ((a_val - base_val) + (c_val - b_val)) / 2
        graphrag_main = ((b_val - base_val) + (c_val - a_val)) / 2
        interaction = (c_val - a_val) - (b_val - base_val)
        combined = c_val - base_val
        rows.append(
            (
                metric,
                finetune_main,
                graphrag_main,
                interaction,
                combined,
            )
        )
    lines.append("| 指标 | 微调主效应 | GraphRAG 主效应 | 交互项 | 组合效果(Exp-C - Baseline) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for metric, finetune_main, graphrag_main, interaction, combined in rows:
        lines.append(
            f"| {metric} | {format_float(finetune_main)} | {format_float(graphrag_main)} | {format_float(interaction)} | {format_float(combined)} |"
        )
    lines.append("")

    lines.append("## 13.5 统计显著性检验")
    lines.append("")
    lines.append("| 比较 | 指标 | 平均差值 | 95% CI | p-value | 方法 | 样本数 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for key in ["Baseline_vs_Exp-A", "Baseline_vs_Exp-B", "Baseline_vs_Exp-C"]:
        info = significance[key]
        method = info["method"]
        for metric in METRICS:
            metric_info = info["metrics"][metric]
            mean_diff = metric_info["mean_diff"]
            ci_text = "N/A"
            if "ci_low" in metric_info:
                ci_text = f"[{format_float(metric_info['ci_low'])}, {format_float(metric_info['ci_high'])}]"
            p_value = metric_info.get("p_value", float("nan"))
            n = metric_info.get("n", "")
            lines.append(
                f"| {key} | {metric} | {format_float(mean_diff)} | {ci_text} | {format_float(p_value, 4)} | {method} | {n} |"
            )
    lines.append("")
    lines.append("注: 若缺少逐样本数据，则采用近似正态检验作为替代。")
    lines.append("")

    lines.append("## 13.6 可视化图表")
    lines.append("")
    lines.append(f"![Overall comparison bar chart]({bar_path.relative_to(output_report.parent)})")
    lines.append("")
    lines.append(f"![Token_F1 by type radar chart]({radar_path.relative_to(output_report.parent)})")
    lines.append("")

    lines.append("## 13.7 结论与备注")
    lines.append("")
    analysis_notes = summary.get("analysis", {})
    findings = analysis_notes.get("key_findings", [])
    notes = analysis_notes.get("notes", [])
    if findings:
        lines.append("关键发现:")
        lines.extend([f"- {item}" for item in findings])
        lines.append("")
    if notes:
        lines.append("备注:")
        lines.extend([f"- {item}" for item in notes])
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary)
    exp_dir = Path(args.experiment_dir)
    output_report = Path(args.output_report)
    output_figures = Path(args.output_figures)

    summary = load_json(summary_path)

    ensure_dir(output_figures)
    ensure_dir(output_report.parent)

    bar_path = generate_bar_chart(summary, output_figures)
    radar_path = generate_radar_chart(summary, output_figures)

    significance = {
        "Baseline_vs_Exp-A": compute_significance(
            summary, exp_dir, "Baseline", "Exp-A", args.n_bootstrap, args.seed
        ),
        "Baseline_vs_Exp-B": compute_significance(
            summary, exp_dir, "Baseline", "Exp-B", args.n_bootstrap, args.seed
        ),
        "Baseline_vs_Exp-C": compute_significance(
            summary, exp_dir, "Baseline", "Exp-C", args.n_bootstrap, args.seed
        ),
    }

    report = build_report(summary, significance, bar_path, radar_path, output_report)
    output_report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
