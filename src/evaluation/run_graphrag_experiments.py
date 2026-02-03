#!/usr/bin/env python3
"""GraphRAG 对照实验执行脚本。

实验组:
- Exp-B: BGE-M3(原始) + GraphRAG
- Exp-C: BGE-M3(微调) + GraphRAG

注意:
- 需要在 graphrag conda 环境中运行
- 当前 GraphRAG 索引使用微调后的 BGE-M3 构建
- Exp-B 和 Exp-C 使用相同的 GraphRAG 索引

使用方法:
    source /home/nosudo/qianyj/miniconda3/bin/activate graphrag
    python run_graphrag_experiments.py --experiments exp-b,exp-c
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import string
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ExperimentConfig:
    key: str
    name: str
    use_finetuned: bool


EXPERIMENTS: dict[str, ExperimentConfig] = {
    "exp-b": ExperimentConfig("exp-b", "Exp-B", False),
    "exp-c": ExperimentConfig("exp-c", "Exp-C", True),
}


@dataclass
class TestSample:
    query: str
    pos: list[str]
    neg: list[str]
    answer: Any
    answer_type: str
    scale: str


@dataclass
class SampleResult:
    query: str
    prediction: str
    answer: Any
    answer_type: str
    scale: str
    em: float
    token_f1: float
    contexts: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query, "prediction": self.prediction, "answer": self.answer,
            "answer_type": self.answer_type, "scale": self.scale,
            "em": self.em, "token_f1": self.token_f1, "contexts": self.contexts,
        }


def load_test_data(path: str) -> list[TestSample]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("query") or r.get("answer") is None:
                continue
            samples.append(TestSample(
                query=r["query"], pos=r.get("pos", []), neg=r.get("neg", []),
                answer=r["answer"], answer_type=r.get("answer_type", ""),
                scale=r.get("scale", ""),
            ))
    print(f"加载 {len(samples)} 个测试样本")
    return samples


def normalize_answer(s: str) -> str:
    """标准化答案文本。"""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = " ".join(s.split())
    return s


def token_f1(prediction: str, ground_truth: str) -> float:
    """计算 Token-level F1。"""
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not truth_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_sample(prediction: str, sample: TestSample) -> tuple[float, float]:
    """评估单个样本，返回 (EM, Token F1)。"""
    answers = [str(a) for a in (sample.answer if isinstance(sample.answer, list) else [sample.answer])]
    if not answers:
        return 0.0, 0.0

    pred_norm = normalize_answer(prediction)

    if sample.answer_type == "multi-span":
        em = 1.0 if all(normalize_answer(a) in pred_norm for a in answers) else 0.0
    else:
        em = 1.0 if pred_norm == normalize_answer(answers[0]) else 0.0

    f1 = token_f1(prediction, " ".join(answers))
    return em, f1


def aggregate_metrics(results: list[SampleResult]) -> dict:
    if not results:
        return {"EM": 0.0, "Token_F1": 0.0, "num_samples": 0}
    return {
        "EM": sum(r.em for r in results) / len(results),
        "Token_F1": sum(r.token_f1 for r in results) / len(results),
        "num_samples": len(results),
    }


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def parse_experiments(raw: str) -> list[str]:
    if not raw or raw.lower() == "all":
        return list(EXPERIMENTS.keys())
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    unknown = [item for item in items if item not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"未知实验组: {unknown}. 可选: {list(EXPERIMENTS)}")
    return items


def run_graphrag_experiment(
    exp: ExperimentConfig,
    samples: list[TestSample],
    graphrag_root: Path,
) -> dict[str, Any]:
    """运行 GraphRAG 实验。"""
    import pandas as pd
    from graphrag.config.load_config import load_config
    from graphrag.api.query import local_search

    print(f"\n{'='*60}")
    print(f"运行实验: {exp.name}")
    print(f"  GraphRAG 根目录: {graphrag_root}")
    print(f"  使用微调模型: {exp.use_finetuned}")
    print(f"  注意: GraphRAG 索引使用微调 BGE-M3 构建")
    print(f"{'='*60}")

    config = load_config(str(graphrag_root))
    output_dir = graphrag_root / "output"

    # 检查必要文件
    required_files = ["entities.parquet", "communities.parquet", "community_reports.parquet",
                      "text_units.parquet", "relationships.parquet"]
    for fname in required_files:
        fpath = output_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"GraphRAG 索引文件不存在: {fpath}")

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

    query_results = asyncio.run(run_all_queries(samples))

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
    overall = aggregate_metrics(results)
    by_type: dict[str, list[SampleResult]] = {}
    for r in results:
        by_type.setdefault(r.answer_type or "unknown", []).append(r)
    type_metrics = {k: aggregate_metrics(v) for k, v in by_type.items()}

    return {
        "experiment": exp.name,
        "rag_type": "graphrag",
        "use_finetuned": exp.use_finetuned,
        "overall": overall,
        "by_type": type_metrics,
        "error_count": error_count,
        "total_samples": len(results),
        "samples": [r.to_dict() for r in results],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 GraphRAG 对照实验")
    parser.add_argument("--experiments", default="all", help="all 或逗号分隔: exp-b,exp-c")
    parser.add_argument("--test-data", default="data/splits/test_with_answers.jsonl")
    parser.add_argument("--output-dir", default="results/experiments")
    parser.add_argument("--graphrag-root", default="data/graphrag")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_keys = parse_experiments(args.experiments)

    # 使用绝对路径
    test_data_path = PROJECT_ROOT / args.test_data
    output_dir = PROJECT_ROOT / args.output_dir
    graphrag_root = PROJECT_ROOT / args.graphrag_root

    samples = load_test_data(str(test_data_path))

    results_by_exp: dict[str, dict[str, Any]] = {}

    for key in exp_keys:
        exp = EXPERIMENTS[key]
        payload = run_graphrag_experiment(exp, samples, graphrag_root)
        results_by_exp[key] = payload
        output_path = output_dir / f"{exp.name}.json"
        save_json(payload, output_path)
        print(f"结果已保存: {output_path}")

    # 打印结果
    print("\n" + "=" * 60)
    print("实验结果汇总")
    print("=" * 60)
    for key in exp_keys:
        overall = results_by_exp[key]["overall"]
        print(f"  {EXPERIMENTS[key].name}: EM={overall['EM']:.4f}, Token_F1={overall['Token_F1']:.4f}")


if __name__ == "__main__":
    main()
