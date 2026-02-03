#!/usr/bin/env python3
"""统一对照实验执行脚本 V2 (全部使用 CoT + Reranker)。

实验组:
- 12.1 Baseline: BGE-M3(原始) + 普通RAG + CoT + Reranker
- 12.2 Exp-A: BGE-M3(微调) + 普通RAG + CoT + Reranker
- 12.3 Exp-B: BGE-M3(原始) + GraphRAG + CoT + Reranker
- 12.4 Exp-C: BGE-M3(微调) + GraphRAG + CoT + Reranker

使用方法:
    python run_all_experiments_v2.py --experiments all
    python run_all_experiments_v2.py --experiments baseline,exp-a
    python run_all_experiments_v2.py --experiments exp-b,exp-c
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation.baseline_rag import BaselineRAG
from evaluation.cot_prompt import build_messages, extract_answer
from evaluation.metrics import normalize_answer, token_f1 as compute_token_f1
from evaluation.reranker import DEFAULT_MODEL as DEFAULT_RERANKER, Reranker


# 单位映射
UNIT_ALIASES = {
    "%": "percent", "percent": "percent", "percentage": "percent",
    "k": "thousand", "thousand": "thousand", "thousands": "thousand",
    "m": "million", "million": "million", "millions": "million",
    "b": "billion", "bn": "billion", "billion": "billion", "billions": "billion",
}
UNIT_MULTIPLIER = {
    "percent": 1.0, "thousand": 1_000.0, "million": 1_000_000.0, "billion": 1_000_000_000.0,
}
NUM_PATTERN = re.compile(
    r"(-?\d[\d,]*\.?\d*|\.\d+)\s*(%|percent|percentage|thousand|thousands|million|millions|billion|billions|k|m|b|bn)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExperimentConfig:
    key: str
    name: str
    rag_type: str  # "baseline" or "graphrag"
    use_finetuned: bool
    index_path: str  # for baseline RAG
    model_path: str  # embedding model path


EXPERIMENTS: dict[str, ExperimentConfig] = {
    "baseline": ExperimentConfig(
        "baseline", "Baseline", "baseline", False,
        "data/indexes/baseline_bge_m3.index",
        "BAAI/bge-m3",
    ),
    "exp-a": ExperimentConfig(
        "exp-a", "Exp-A", "baseline", True,
        "data/indexes/finetuned_bge_m3.index",
        str(PROJECT_ROOT / "models/bge-m3-finance"),
    ),
    "exp-b": ExperimentConfig(
        "exp-b", "Exp-B", "graphrag", False,
        "data/graphrag",  # 使用 output_original_bge 子目录
        "BAAI/bge-m3",
    ),
    "exp-c": ExperimentConfig(
        "exp-c", "Exp-C", "graphrag", True,
        "data/graphrag",  # 使用 output 子目录
        str(PROJECT_ROOT / "models/bge-m3-finance"),
    ),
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
    raw_output: str
    answer: Any
    answer_type: str
    scale: str
    em: float
    token_f1: float
    contexts: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query, "prediction": self.prediction, "raw_output": self.raw_output,
            "answer": self.answer, "answer_type": self.answer_type, "scale": self.scale,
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
                answer=r["answer"], answer_type=r.get("answer_type", "") or "",
                scale=r.get("scale", "") or "",
            ))
    print(f"加载 {len(samples)} 个测试样本")
    return samples


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def _normalize_unit(unit: str | None) -> str | None:
    return UNIT_ALIASES.get(unit.lower()) if unit else None


def _scale_multiplier(scale: str) -> float:
    if not scale:
        return 1.0
    normalized = UNIT_ALIASES.get(scale.lower(), scale.lower())
    return UNIT_MULTIPLIER.get(normalized, 1.0)


def _extract_numbers(text: str) -> list[tuple[float, str | None]]:
    text = re.sub(r"\(\s*(-?\d[\d,]*\.?\d*)\s*\)", r"-\1", text)
    results = []
    for m in NUM_PATTERN.finditer(text):
        try:
            value = _to_float(m.group(1))
            unit = _normalize_unit(m.group(2))
            results.append((value, unit))
        except ValueError:
            continue
    return results


def _numeric_close(pred: float, truth: float) -> bool:
    if not (math.isfinite(pred) and math.isfinite(truth)):
        return False
    diff = abs(pred - truth)
    if diff <= 0.01:
        return True
    if truth == 0:
        return False
    return diff / abs(truth) <= 0.005


def arithmetic_match(prediction: str, answer: Any, scale: str) -> bool:
    scale = scale or ""
    multiplier = _scale_multiplier(scale)
    normalized_scale = UNIT_ALIASES.get(scale.lower(), scale.lower()) if scale else ""

    truth_values = []
    items = answer if isinstance(answer, list) else [answer]
    for item in items:
        if isinstance(item, (int, float)):
            truth_values.append(float(item) * multiplier)
        else:
            for val, unit in _extract_numbers(str(item)):
                if unit:
                    truth_values.append(val * UNIT_MULTIPLIER[unit])
                else:
                    truth_values.append(val * multiplier)

    if not truth_values:
        return False

    pred_values = []
    for val, unit in _extract_numbers(prediction):
        if unit:
            pred_values.append(val * UNIT_MULTIPLIER[unit])
        else:
            pred_values.append(val)
            pred_values.append(val * multiplier)
            if normalized_scale == "percent" and 0 <= val <= 1:
                pred_values.append(val * 100.0)

    if not pred_values:
        return False

    for truth in truth_values:
        for pred in pred_values:
            if _numeric_close(pred, truth):
                return True
    return False


def evaluate_sample(prediction: str, sample: TestSample) -> tuple[float, float]:
    if sample.answer_type == "arithmetic":
        matched = arithmetic_match(prediction, sample.answer, sample.scale)
        score = 1.0 if matched else 0.0
        return score, score

    answers = [str(a) for a in (sample.answer if isinstance(sample.answer, list) else [sample.answer])]
    if not answers:
        return 0.0, 0.0

    pred_norm = normalize_answer(prediction)

    if sample.answer_type == "multi-span":
        em = 1.0 if all(normalize_answer(a) in pred_norm for a in answers) else 0.0
    else:
        em = 1.0 if any(pred_norm == normalize_answer(a) for a in answers) else 0.0

    f1 = max(compute_token_f1(prediction, a) for a in answers)
    return em, f1


def aggregate_metrics(results: list[SampleResult]) -> dict:
    if not results:
        return {"EM": 0.0, "Token_F1": 0.0, "num_samples": 0}
    return {
        "EM": sum(r.em for r in results) / len(results),
        "Token_F1": sum(r.token_f1 for r in results) / len(results),
        "num_samples": len(results),
    }


def rerank_contexts(reranker: Reranker, query: str, contexts: list[dict], top_k: int) -> list[dict]:
    if not contexts or top_k <= 0:
        return []
    passages = [ctx.get("text", "") for ctx in contexts]
    reranked = reranker.rerank(query, passages, top_k=min(top_k, len(passages)))
    results = []
    for item in reranked:
        idx = item.get("index", -1)
        if 0 <= idx < len(contexts):
            ctx = dict(contexts[idx])
            ctx["rerank_score"] = item.get("score", 0.0)
            results.append(ctx)
    return results


class LLMClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        try:
            from openai import OpenAI
            self.client = OpenAI(base_url=self.base_url, api_key="dummy")
        except ImportError:
            self.client = None

    def generate(self, model: str, messages: list[dict], temperature: float = 0.0,
                 max_tokens: int = 512, timeout: float = 120.0) -> str:
        if self.client:
            response = self.client.chat.completions.create(
                model=model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, timeout=timeout,
            )
            return (response.choices[0].message.content or "").strip()

        import urllib.request
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
        return (data["choices"][0]["message"]["content"] or "").strip()


class GraphRAGRetriever:
    """GraphRAG 检索器，只获取上下文不生成答案。"""

    def __init__(self, graphrag_root: Path, embedding_model_path: str, use_finetuned: bool, use_gpu: bool = True):
        import pandas as pd
        from FlagEmbedding import BGEM3FlagModel
        import numpy as np

        self.graphrag_root = graphrag_root
        # 根据是否使用微调模型选择不同的输出目录
        if use_finetuned:
            output_dir = graphrag_root / "output"
        else:
            output_dir = graphrag_root / "output_original_bge"

        if not output_dir.exists():
            raise FileNotFoundError(f"GraphRAG 输出目录不存在: {output_dir}")

        # 加载 text_units
        self.text_units = pd.read_parquet(output_dir / "text_units.parquet")
        print(f"加载 {len(self.text_units)} 个 text units")

        # 加载 entities 用于增强检索
        self.entities = pd.read_parquet(output_dir / "entities.parquet")
        print(f"加载 {len(self.entities)} 个实体")

        # 加载嵌入模型
        self._model = BGEM3FlagModel(embedding_model_path, use_fp16=use_gpu)

        # 预计算 text_units 嵌入
        texts = self.text_units["text"].tolist()
        self._embeddings = self._encode(texts)

    def _encode(self, texts: list[str]) -> "np.ndarray":
        import numpy as np
        result = self._model.encode(
            texts, batch_size=32, return_dense=True, return_sparse=False, return_colbert_vecs=False,
        )
        embeddings = result["dense_vecs"]
        if hasattr(embeddings, "cpu"):
            embeddings = embeddings.cpu().numpy()
        embeddings = np.atleast_2d(embeddings).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.maximum(norms, 1e-12)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        import numpy as np

        query_vec = self._encode([query])
        scores = np.dot(self._embeddings, query_vec.T).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            row = self.text_units.iloc[idx]
            # 获取关联实体 (处理 numpy array 或 list)
            entity_ids_raw = row.get("entity_ids", None)
            entity_ids = []
            if entity_ids_raw is not None:
                if hasattr(entity_ids_raw, "tolist"):
                    entity_ids = entity_ids_raw.tolist() or []
                elif isinstance(entity_ids_raw, list):
                    entity_ids = entity_ids_raw
            related_entities = []
            if entity_ids and len(self.entities) > 0:
                for eid in entity_ids[:5]:
                    ent = self.entities[self.entities["id"] == eid]
                    if len(ent) > 0:
                        related_entities.append(ent.iloc[0].get("title", ""))

            results.append({
                "doc_id": row.get("id", str(idx)),
                "text": row["text"],
                "score": float(scores[idx]),
                "related_entities": related_entities,
            })
        return results


def run_baseline_experiment(
    exp: ExperimentConfig,
    samples: list[TestSample],
    reranker: Reranker,
    llm_client: LLMClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """运行普通 RAG 实验。"""
    print(f"\n{'='*60}")
    print(f"运行实验: {exp.name} (普通RAG)")
    print(f"  索引路径: {exp.index_path}")
    print(f"  嵌入模型: {exp.model_path}")
    print(f"  使用微调模型: {exp.use_finetuned}")
    print(f"{'='*60}")

    index_path = PROJECT_ROOT / exp.index_path
    rag = BaselineRAG(exp.model_path, use_gpu=not args.no_gpu)
    rag.load_index(str(index_path))

    results: list[SampleResult] = []

    for sample in tqdm(samples, desc=f"{exp.name}"):
        # 1. 初始检索
        initial_contexts = rag.search(sample.query, top_k=args.initial_k)

        # 2. Reranker 重排序
        contexts = rerank_contexts(reranker, sample.query, initial_contexts, args.top_k)

        # 3. 构建 CoT Prompt
        messages = build_messages(
            question=sample.query, contexts=contexts,
            answer_type=sample.answer_type, max_chars=args.max_context_chars,
        )

        # 4. 调用 LLM
        raw_output = ""
        for attempt in range(3):
            try:
                raw_output = llm_client.generate(
                    model=args.llm_model, messages=messages,
                    temperature=args.temperature, max_tokens=args.max_tokens,
                )
                break
            except Exception as e:
                if attempt == 2:
                    print(f"LLM 调用失败: {e}")
                time.sleep(2 ** attempt)

        # 5. 提取答案
        prediction = extract_answer(raw_output, sample.answer_type)

        # 6. 评估
        em, f1 = evaluate_sample(prediction, sample)
        results.append(SampleResult(
            query=sample.query, prediction=prediction, raw_output=raw_output,
            answer=sample.answer, answer_type=sample.answer_type, scale=sample.scale,
            em=em, token_f1=f1, contexts=contexts,
        ))

    return summarize_results(exp, results, args)


def run_graphrag_experiment(
    exp: ExperimentConfig,
    samples: list[TestSample],
    reranker: Reranker,
    llm_client: LLMClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """运行 GraphRAG 实验。"""
    print(f"\n{'='*60}")
    print(f"运行实验: {exp.name} (GraphRAG)")
    print(f"  GraphRAG 路径: {exp.index_path}")
    print(f"  嵌入模型: {exp.model_path}")
    print(f"  使用微调模型: {exp.use_finetuned}")
    print(f"{'='*60}")

    graphrag_root = PROJECT_ROOT / exp.index_path

    retriever = GraphRAGRetriever(graphrag_root, exp.model_path, exp.use_finetuned, use_gpu=not args.no_gpu)

    results: list[SampleResult] = []

    for sample in tqdm(samples, desc=f"{exp.name}"):
        # 1. GraphRAG 检索
        initial_contexts = retriever.search(sample.query, top_k=args.initial_k)

        # 2. Reranker 重排序
        contexts = rerank_contexts(reranker, sample.query, initial_contexts, args.top_k)

        # 3. 构建 CoT Prompt
        messages = build_messages(
            question=sample.query, contexts=contexts,
            answer_type=sample.answer_type, max_chars=args.max_context_chars,
        )

        # 4. 调用 LLM
        raw_output = ""
        for attempt in range(3):
            try:
                raw_output = llm_client.generate(
                    model=args.llm_model, messages=messages,
                    temperature=args.temperature, max_tokens=args.max_tokens,
                )
                break
            except Exception as e:
                if attempt == 2:
                    print(f"LLM 调用失败: {e}")
                time.sleep(2 ** attempt)

        # 5. 提取答案
        prediction = extract_answer(raw_output, sample.answer_type)

        # 6. 评估
        em, f1 = evaluate_sample(prediction, sample)
        results.append(SampleResult(
            query=sample.query, prediction=prediction, raw_output=raw_output,
            answer=sample.answer, answer_type=sample.answer_type, scale=sample.scale,
            em=em, token_f1=f1, contexts=contexts,
        ))

    return summarize_results(exp, results, args)


def summarize_results(exp: ExperimentConfig, results: list[SampleResult], args: argparse.Namespace) -> dict[str, Any]:
    overall = aggregate_metrics(results)
    by_type: dict[str, list[SampleResult]] = {}
    for r in results:
        by_type.setdefault(r.answer_type or "unknown", []).append(r)
    type_metrics = {k: aggregate_metrics(v) for k, v in by_type.items()}

    return {
        "experiment": exp.name,
        "rag_type": exp.rag_type,
        "use_finetuned": exp.use_finetuned,
        "config": {
            "initial_k": args.initial_k,
            "top_k": args.top_k,
            "reranker_model": args.reranker_model,
            "llm_model": args.llm_model,
        },
        "overall": overall,
        "by_type": type_metrics,
        "total_samples": len(results),
        "samples": [r.to_dict() for r in results],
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行对照实验 (CoT + Reranker)")
    parser.add_argument("--experiments", default="all", help="all 或逗号分隔: baseline,exp-a,exp-b,exp-c")
    parser.add_argument("--test-data", default="data/splits/test_with_answers.jsonl")
    parser.add_argument("--output-dir", default="results/experiments_v2")
    parser.add_argument("--initial-k", type=int, default=10, help="初始检索数量")
    parser.add_argument("--top-k", type=int, default=5, help="重排序后 Top-K")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--llm-model", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-context-chars", type=int, default=1500)
    parser.add_argument("--no-gpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_keys = parse_experiments(args.experiments)

    test_data_path = PROJECT_ROOT / args.test_data
    output_dir = PROJECT_ROOT / args.output_dir

    print(f"配置: 初始检索 Top-{args.initial_k} -> Rerank 到 Top-{args.top_k}")
    print(f"实验组: {exp_keys}")

    samples = load_test_data(str(test_data_path))

    print(f"加载 Reranker: {args.reranker_model}")
    reranker = Reranker(args.reranker_model, use_gpu=not args.no_gpu)

    llm_client = LLMClient(args.base_url)

    results_by_exp: dict[str, dict[str, Any]] = {}

    for key in exp_keys:
        exp = EXPERIMENTS[key]

        if exp.rag_type == "baseline":
            payload = run_baseline_experiment(exp, samples, reranker, llm_client, args)
        else:
            payload = run_graphrag_experiment(exp, samples, reranker, llm_client, args)

        results_by_exp[key] = payload
        output_path = output_dir / f"{exp.name}.json"
        save_json(payload, output_path)
        print(f"结果已保存: {output_path}")

    # 打印汇总
    print("\n" + "=" * 60)
    print("实验结果汇总")
    print("=" * 60)
    print(f"{'实验':<12} {'EM':>8} {'Token_F1':>10} {'RAG类型':<10} {'微调':<6}")
    print("-" * 60)
    for key in exp_keys:
        exp = EXPERIMENTS[key]
        overall = results_by_exp[key]["overall"]
        print(f"{exp.name:<12} {overall['EM']:>8.4f} {overall['Token_F1']:>10.4f} {exp.rag_type:<10} {str(exp.use_finetuned):<6}")


if __name__ == "__main__":
    main()
