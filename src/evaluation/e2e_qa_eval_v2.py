#!/usr/bin/env python3
"""端到端问答评估脚本 V2 (集成 CoT + Reranker)。

流程:
1. 加载 RAG 索引
2. 检索 Top-InitialK 文档
3. Reranker 重排序到 Top-K
4. 构建 CoT Prompt 并调用 LLM
5. XML 标签提取答案
6. 计算 EM 和 Token F1
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.baseline_rag import BaselineRAG
from evaluation.cot_prompt import build_messages, extract_answer
from evaluation.metrics import normalize_answer, token_f1
from evaluation.reranker import DEFAULT_MODEL as DEFAULT_RERANKER, Reranker

# 单位映射 (复用自 e2e_qa_eval.py)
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
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"警告: 第 {line_num} 行 JSON 解析失败: {e}")
                continue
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
    # 处理括号负数: (123) 或 ( 123 ) -> -123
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

    f1 = max(token_f1(prediction, a) for a in answers)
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
    """使用 Reranker 对检索结果重排序。"""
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


def main():
    parser = argparse.ArgumentParser(description="端到端问答评估 (CoT + Reranker)")
    parser.add_argument("--index-path", required=True, help="RAG 索引路径")
    parser.add_argument("--model-path", required=True, help="嵌入模型路径")
    parser.add_argument("--test-data", default="data/splits/test_with_answers.jsonl")
    parser.add_argument("--output", default="results/e2e_qa/baseline_cot_rerank.json")
    parser.add_argument("--initial-k", type=int, default=20, help="初始检索数量")
    parser.add_argument("--top-k", type=int, default=5, help="重排序后 Top-K")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER, help="Reranker 模型")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--llm-model", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-context-chars", type=int, default=1500)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    samples = load_test_data(args.test_data)

    initial_k = max(args.initial_k, args.top_k)
    print(f"配置: 初始检索 Top-{initial_k} → Rerank 到 Top-{args.top_k}")

    print(f"加载 RAG 索引: {args.index_path}")
    rag = BaselineRAG(args.model_path, use_gpu=not args.no_gpu)
    rag.load_index(args.index_path)

    print(f"加载 Reranker: {args.reranker_model}")
    reranker = Reranker(args.reranker_model, use_gpu=not args.no_gpu)

    client = LLMClient(args.base_url)
    results: list[SampleResult] = []

    for sample in tqdm(samples, desc="评估中"):
        # 1. 初始检索
        initial_contexts = rag.search(sample.query, top_k=initial_k)

        # 2. Reranker 重排序
        contexts = rerank_contexts(reranker, sample.query, initial_contexts, args.top_k)

        # 3. 构建 CoT Prompt
        messages = build_messages(
            question=sample.query,
            contexts=contexts,
            answer_type=sample.answer_type,
            max_chars=args.max_context_chars,
        )

        # 4. 调用 LLM
        raw_output = ""
        for attempt in range(3):
            try:
                raw_output = client.generate(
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

    # 汇总
    overall = aggregate_metrics(results)
    by_type: dict[str, list[SampleResult]] = {}
    for r in results:
        by_type.setdefault(r.answer_type or "unknown", []).append(r)
    type_metrics = {k: aggregate_metrics(v) for k, v in by_type.items()}

    output = {
        "config": {
            "initial_k": initial_k, "top_k": args.top_k,
            "reranker_model": args.reranker_model, "llm_model": args.llm_model,
        },
        "overall": overall,
        "by_type": type_metrics,
        "samples": [r.to_dict() for r in results],
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\n整体指标:")
    print(f"  EM: {overall['EM']:.4f}")
    print(f"  Token F1: {overall['Token_F1']:.4f}")
    print("\n分类型指标:")
    for atype, metrics in type_metrics.items():
        print(f"  {atype}: EM={metrics['EM']:.4f}, Token F1={metrics['Token_F1']:.4f}, N={metrics['num_samples']}")
    print(f"\n详细结果已保存至: {args.output}")


if __name__ == "__main__":
    main()
