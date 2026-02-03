#!/usr/bin/env python3
"""扩展测试集，关联 TAT-DQA 原始数据集中的 answer、answer_type、scale 字段。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: str) -> list[dict]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples


def build_question_map(tatdqa_path: str) -> dict[str, dict]:
    """构建 question -> {answer, answer_type, scale} 映射。"""
    with open(tatdqa_path, encoding="utf-8") as f:
        dataset = json.load(f)

    q_map = {}
    for doc in dataset:
        for q in doc.get("questions", []):
            question = q.get("question")
            if not question:
                continue
            q_map[question] = {
                "answer": q.get("answer"),
                "answer_type": q.get("answer_type", ""),
                "scale": q.get("scale", ""),
            }
    return q_map


def main():
    parser = argparse.ArgumentParser(description="扩展测试集，关联答案字段")
    parser.add_argument("--test-jsonl", default="data/splits/test.jsonl")
    parser.add_argument("--tatdqa-json", default="data/qa/tatdqa_dataset_dev.json")
    parser.add_argument("--output", default="data/splits/test_with_answers.jsonl")
    args = parser.parse_args()

    test_samples = load_jsonl(args.test_jsonl)
    q_map = build_question_map(args.tatdqa_json)

    extended = []
    missing = []
    for sample in test_samples:
        query = sample.get("query")
        if query not in q_map:
            missing.append(query)
            continue
        merged = {**sample, **q_map[query]}
        extended.append(merged)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for sample in extended:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"写入 {len(extended)} 条样本到 {args.output}")
    if missing:
        print(f"警告: {len(missing)} 条样本未找到匹配的答案")


if __name__ == "__main__":
    main()
