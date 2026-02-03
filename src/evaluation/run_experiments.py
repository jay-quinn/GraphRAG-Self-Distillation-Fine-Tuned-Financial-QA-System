#!/usr/bin/env python3
"""对照实验执行脚本。

实验组:
1) Baseline: BGE-M3(原始) + 普通RAG
2) Exp-A:    BGE-M3(微调) + 普通RAG
3) Exp-B:    BGE-M3(原始) + GraphRAG
4) Exp-C:    BGE-M3(微调) + GraphRAG

注意:
- GraphRAG 实验 (Exp-B, Exp-C) 使用预构建的索引
- 当前 GraphRAG 索引使用微调后的 BGE-M3 构建
- 若需区分原始/微调嵌入模型，需分别构建两套 GraphRAG 索引

使用方法:
    # 运行所有实验
    python run_experiments.py --experiments all

    # 运行指定实验
    python run_experiments.py --experiments baseline,exp-a

    # 仅运行普通RAG实验（不需要graphrag环境）
    python run_experiments.py --experiments baseline,exp-a

    # 在 graphrag 环境中运行 GraphRAG 实验
    source /home/nosudo/qianyj/miniconda3/bin/activate graphrag
    python run_experiments.py --experiments exp-b,exp-c
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# 延迟导入 baseline_rag（需要 faiss）
# from evaluation.baseline_rag import BaselineRAG
from evaluation.e2e_qa_eval import (
    LLMClient,
    SYSTEM_PROMPT,
    SampleResult,
    TestSample,
    aggregate_metrics,
    build_prompt,
    evaluate_sample,
    load_test_data,
)


@dataclass(frozen=True)
class ExperimentConfig:
    key: str
    name: str
    rag_type: str  # "baseline" | "graphrag"
    use_finetuned: bool


EXPERIMENTS: dict[str, ExperimentConfig] = {
    "baseline": ExperimentConfig("baseline", "Baseline", "baseline", False),
    "exp-a": ExperimentConfig("exp-a", "Exp-A", "baseline", True),
    "exp-b": ExperimentConfig("exp-b", "Exp-B", "graphrag", False),
    "exp-c": ExperimentConfig("exp-c", "Exp-C", "graphrag", True),
}


def parse_experiments(raw: str) -> list[str]:
    """解析实验列表参数。"""
    if not raw or raw.lower() == "all":
        return list(EXPERIMENTS.keys())
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    unknown = [item for item in items if item not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"未知实验组: {unknown}. 可选: {list(EXPERIMENTS)}")
    return items


def save_json(obj: Any, path: Path) -> None:
    """保存 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run_baseline_experiment(
    exp: ExperimentConfig,
    samples: list[TestSample],
    index_path: str,
    model_path: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """运行普通 RAG 实验。"""
    # 延迟导入（需要 faiss）
    from evaluation.baseline_rag import BaselineRAG

    print(f"\n{'='*60}")
    print(f"运行实验: {exp.name}")
    print(f"  索引: {index_path}")
    print(f"  模型: {model_path}")
    print(f"{'='*60}")

    rag = BaselineRAG(model_path, use_gpu=not args.no_gpu, batch_size=args.batch_size)
    rag.load_index(index_path)
    client = LLMClient(args.base_url)

    results: list[SampleResult] = []
    for sample in tqdm(samples, desc=f"{exp.name}"):
        contexts = rag.search(sample.query, top_k=args.top_k)
        prompt = build_prompt(sample.query, contexts, args.max_context_chars)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        prediction = ""
        for attempt in range(3):
            try:
                prediction = client.generate(
                    model=args.llm_model,
                    messages=messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                break
            except Exception as e:
                if attempt == 2:
                    print(f"LLM 调用失败: {e}")
                else:
                    time.sleep(2 ** attempt)

        em, f1 = evaluate_sample(prediction, sample)
        results.append(SampleResult(
            query=sample.query,
            prediction=prediction,
            answer=sample.answer,
            answer_type=sample.answer_type,
            scale=sample.scale,
            em=em,
            token_f1=f1,
            contexts=contexts,
        ))

    return summarize_results(exp, results)


def run_graphrag_experiment(
    exp: ExperimentConfig,
    samples: list[TestSample],
    graphrag_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """运行 GraphRAG 实验。

    注意: 需要在 graphrag conda 环境中运行，或确保 graphrag 包已安装。
    当前 GraphRAG 索引使用微调后的 BGE-M3 构建，Exp-B 和 Exp-C 使用相同索引。
    """
    import asyncio

    print(f"\n{'='*60}")
    print(f"运行实验: {exp.name}")
    print(f"  GraphRAG 根目录: {graphrag_root}")
    print(f"  使用微调模型: {exp.use_finetuned}")
    print(f"  注意: GraphRAG 索引使用微调 BGE-M3 构建")
    print(f"{'='*60}")

    # 延迟导入 graphrag
    try:
        import pandas as pd
        from graphrag.config.load_config import load_config
        from graphrag.api.query import local_search
    except ImportError as e:
        raise ImportError(
            f"无法导入 graphrag 模块: {e}\n"
            "请确保在 graphrag conda 环境中运行，或安装 graphrag 包。\n"
            "激活环境: source /home/nosudo/qianyj/miniconda3/bin/activate graphrag"
        )

    # 加载配置
    config = load_config(str(graphrag_root))
    output_dir = graphrag_root / "output"

    # 检查必要文件
    required_files = ["entities.parquet", "communities.parquet", "community_reports.parquet",
                      "text_units.parquet", "relationships.parquet"]
    for fname in required_files:
        fpath = output_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"GraphRAG 索引文件不存在: {fpath}")

    # 加载索引数据 (DataFrame 格式)
    print("加载 GraphRAG 索引数据...")
    entities = pd.read_parquet(output_dir / "entities.parquet")
    communities = pd.read_parquet(output_dir / "communities.parquet")
    community_reports = pd.read_parquet(output_dir / "community_reports.parquet")
    text_units = pd.read_parquet(output_dir / "text_units.parquet")
    relationships = pd.read_parquet(output_dir / "relationships.parquet")

    print(f"  实体数: {len(entities)}")
    print(f"  社区数: {len(communities)}")
    print(f"  关系数: {len(relationships)}")

    async def run_all_queries(samples: list[TestSample]) -> list[tuple[str, list[dict], str | None]]:
        """批量执行所有 GraphRAG 查询。"""
        results = []
        for sample in tqdm(samples, desc=f"{exp.name}"):
            try:
                response, context_data = await local_search(
                    config=config,
                    entities=entities,
                    communities=communities,
                    community_reports=community_reports,
                    text_units=text_units,
                    relationships=relationships,
                    covariates=None,
                    community_level=2,
                    response_type="Single Paragraph",
                    query=sample.query,
                )
                prediction = str(response) if response else ""
                # 提取上下文
                contexts = []
                if isinstance(context_data, dict):
                    for key, df in context_data.items():
                        if hasattr(df, "iterrows"):
                            for _, row in df.head(3).iterrows():
                                text = row.get("text", row.get("description", str(row)))
                                contexts.append({"source": key, "text": str(text)[:500]})
                results.append((prediction, contexts, None))
            except Exception as e:
                error_msg = f"GraphRAG 查询失败 [{sample.query[:50]}...]: {e}"
                print(error_msg)
                results.append(("", [], str(e)))
        return results

    # 执行所有查询
    query_results = asyncio.run(run_all_queries(samples))

    # 构建结果
    results: list[SampleResult] = []
    error_count = 0
    for sample, (prediction, contexts, error) in zip(samples, query_results):
        if error:
            error_count += 1
        em, f1 = evaluate_sample(prediction, sample)
        results.append(SampleResult(
            query=sample.query,
            prediction=prediction,
            answer=sample.answer,
            answer_type=sample.answer_type,
            scale=sample.scale,
            em=em,
            token_f1=f1,
            contexts=contexts,
        ))

    if error_count > 0:
        print(f"警告: {error_count}/{len(samples)} 个查询失败")

    return summarize_results(exp, results, error_count)


def summarize_results(exp: ExperimentConfig, results: list[SampleResult], error_count: int = 0) -> dict[str, Any]:
    """汇总实验结果。"""
    overall = aggregate_metrics(results)
    by_type: dict[str, list[SampleResult]] = {}
    for r in results:
        by_type.setdefault(r.answer_type or "unknown", []).append(r)
    type_metrics = {k: aggregate_metrics(v) for k, v in by_type.items()}

    return {
        "experiment": exp.name,
        "rag_type": exp.rag_type,
        "use_finetuned": exp.use_finetuned,
        "overall": overall,
        "by_type": type_metrics,
        "error_count": error_count,
        "total_samples": len(results),
        "samples": [r.to_dict() for r in results],
    }


def build_summary(outputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """构建汇总报告。"""
    summary: dict[str, Any] = {"experiments": {}, "comparison": {}}

    for key, payload in outputs.items():
        exp = EXPERIMENTS[key]
        summary["experiments"][exp.name] = {
            "rag_type": exp.rag_type,
            "use_finetuned": exp.use_finetuned,
            "overall": payload.get("overall", {}),
            "by_type": payload.get("by_type", {}),
        }

    # 计算对比
    if "baseline" in outputs and "exp-a" in outputs:
        baseline_em = outputs["baseline"]["overall"].get("EM", 0)
        exp_a_em = outputs["exp-a"]["overall"].get("EM", 0)
        summary["comparison"]["finetuning_effect"] = {
            "baseline_em": baseline_em,
            "exp_a_em": exp_a_em,
            "improvement": exp_a_em - baseline_em,
            "relative_improvement": (exp_a_em - baseline_em) / baseline_em if baseline_em > 0 else 0,
        }

    if "baseline" in outputs and "exp-b" in outputs:
        baseline_em = outputs["baseline"]["overall"].get("EM", 0)
        exp_b_em = outputs["exp-b"]["overall"].get("EM", 0)
        summary["comparison"]["graphrag_effect"] = {
            "baseline_em": baseline_em,
            "exp_b_em": exp_b_em,
            "improvement": exp_b_em - baseline_em,
            "relative_improvement": (exp_b_em - baseline_em) / baseline_em if baseline_em > 0 else 0,
        }

    if "baseline" in outputs and "exp-c" in outputs:
        baseline_em = outputs["baseline"]["overall"].get("EM", 0)
        exp_c_em = outputs["exp-c"]["overall"].get("EM", 0)
        summary["comparison"]["combined_effect"] = {
            "baseline_em": baseline_em,
            "exp_c_em": exp_c_em,
            "improvement": exp_c_em - baseline_em,
            "relative_improvement": (exp_c_em - baseline_em) / baseline_em if baseline_em > 0 else 0,
        }

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行对照实验")
    parser.add_argument("--experiments", default="all",
                        help="all 或逗号分隔: baseline,exp-a,exp-b,exp-c")
    parser.add_argument("--test-data", default="data/splits/test_with_answers.jsonl")
    parser.add_argument("--output-dir", default="results/experiments")

    # 索引和模型路径
    parser.add_argument("--baseline-index", default="data/indexes/baseline_bge_m3.index")
    parser.add_argument("--finetuned-index", default="data/indexes/finetuned_bge_m3.index")
    parser.add_argument("--baseline-model", default="BAAI/bge-m3")
    parser.add_argument("--finetuned-model", default="models/bge-m3-finance")

    # LLM 参数
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--llm-model", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-context-chars", type=int, default=1500)

    # 其他参数
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-gpu", action="store_true")

    # GraphRAG 参数
    parser.add_argument("--graphrag-root", default="data/graphrag")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_keys = parse_experiments(args.experiments)
    samples = load_test_data(args.test_data)

    output_dir = Path(args.output_dir)
    graphrag_root = Path(args.graphrag_root)

    results_by_exp: dict[str, dict[str, Any]] = {}

    for key in exp_keys:
        exp = EXPERIMENTS[key]

        if exp.rag_type == "baseline":
            index_path = args.finetuned_index if exp.use_finetuned else args.baseline_index
            model_path = args.finetuned_model if exp.use_finetuned else args.baseline_model
            payload = run_baseline_experiment(exp, samples, index_path, model_path, args)
        else:
            payload = run_graphrag_experiment(exp, samples, graphrag_root, args)

        results_by_exp[key] = payload
        output_path = output_dir / f"{exp.name}.json"
        save_json(payload, output_path)
        print(f"结果已保存: {output_path}")

    # 生成汇总
    summary = build_summary(results_by_exp)
    save_json(summary, output_dir / "summary.json")

    # 打印结果
    print("\n" + "=" * 60)
    print("实验结果汇总")
    print("=" * 60)
    for key in exp_keys:
        overall = results_by_exp[key]["overall"]
        print(f"  {EXPERIMENTS[key].name}: EM={overall['EM']:.4f}, Token_F1={overall['Token_F1']:.4f}")
    print(f"\n汇总结果已保存至: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
