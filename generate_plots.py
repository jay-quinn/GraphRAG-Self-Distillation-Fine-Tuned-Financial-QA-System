#!/usr/bin/env python3
"""从已有的评估结果生成可视化图表。"""
import json
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent / "src" / "evaluation"))

from embedding_eval import (
    ModelEvalResult,
    EvalMetrics,
    plot_metrics_comparison,
    plot_mode_comparison,
)


def load_results(output_dir: Path) -> list[ModelEvalResult]:
    """从 JSON 文件加载评估结果。"""
    results = []

    # 遍历所有模式目录
    for mode_dir in output_dir.iterdir():
        if not mode_dir.is_dir() or mode_dir.name == "plots":
            continue

        mode = mode_dir.name

        # 遍历该模式下的所有 JSON 文件
        for json_file in mode_dir.glob("*.json"):
            with json_file.open("r", encoding="utf-8") as f:
                data = json.load(f)

            # 转换 metrics 字典为 EvalMetrics 对象
            metrics_dict = data["metrics"]
            metrics = EvalMetrics(
                mrr=metrics_dict.get("MRR", 0.0),
                recall_at_1=metrics_dict.get("Recall@1", 0.0),
                recall_at_3=metrics_dict.get("Recall@3", 0.0),
                recall_at_5=metrics_dict.get("Recall@5", 0.0),
                ndcg_at_1=metrics_dict.get("NDCG@1", 0.0),
                ndcg_at_3=metrics_dict.get("NDCG@3", 0.0),
                ndcg_at_5=metrics_dict.get("NDCG@5", 0.0),
                hit_rate_at_1=metrics_dict.get("Hit_Rate@1", 0.0),
                precision_at_1=metrics_dict.get("Precision@1", 0.0),
                precision_at_3=metrics_dict.get("Precision@3", 0.0),
                precision_at_5=metrics_dict.get("Precision@5", 0.0),
                precision_at_10=metrics_dict.get("Precision@10", 0.0),
                map=metrics_dict.get("MAP", 0.0),
            )

            # 转换为 ModelEvalResult 对象
            result = ModelEvalResult(
                model_name=data["model_name"],
                mode=data["mode"],
                metrics=metrics,
                metadata=data.get("metadata", {}),
            )
            results.append(result)

    return results


if __name__ == "__main__":
    output_dir = Path("results/embedding_eval_multimode")

    print("加载评估结果...")
    results = load_results(output_dir)
    print(f"加载了 {len(results)} 个评估结果")

    # 创建 plots 目录
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    print("\n生成指标对比图...")
    try:
        plot_metrics_comparison(results, plot_dir)
        print(f"✅ 指标对比图已保存: {plot_dir}/metrics_comparison.png")
    except Exception as e:
        print(f"❌ 生成指标对比图失败: {e}")

    print("\n生成模式对比雷达图...")
    try:
        plot_mode_comparison(results, plot_dir)
        print(f"✅ 模式对比雷达图已保存: {plot_dir}/mode_comparison.png")
    except Exception as e:
        print(f"❌ 生成雷达图失败: {e}")

    print("\n✅ 图表生成完成！")
