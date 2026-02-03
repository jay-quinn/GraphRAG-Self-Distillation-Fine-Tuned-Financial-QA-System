#!/usr/bin/env python3
"""将 hard_negatives.json 转换为 FlagEmbedding BGE-M3 微调所需的 JSONL 格式。

输入格式:
    [{"query": "...", "positive": "...", "hard_negatives": [{"text": "...", "type": "..."}]}]

输出格式 (JSONL):
    {"query": "...", "pos": ["..."], "neg": ["...", "..."]}

支持功能:
    - 格式转换 (convert 命令)
    - 数据集划分 (split 命令)
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path


def convert_to_flagembedding_format(
    input_path: Path,
    output_path: Path,
    include_types: set[str] | None = None,
    exclude_types: set[str] | None = None,
    max_negatives: int | None = None,
) -> dict:
    """转换数据格式并返回统计信息。"""
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("输入文件必须是 JSON 数组")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "total": len(data),
        "written": 0,
        "skipped": 0,
        "neg_counts": [],
        "type_counts": Counter(),
    }

    with output_path.open("w", encoding="utf-8") as f:
        for item in data:
            query = item.get("query", "")
            positive = item.get("positive", "")
            hard_negatives = item.get("hard_negatives", [])

            if not query or not positive:
                stats["skipped"] += 1
                continue

            negatives = []
            for neg in hard_negatives:
                neg_type = neg.get("type", "unknown")
                neg_text = neg.get("text", "")

                if not neg_text:
                    continue

                stats["type_counts"][neg_type] += 1

                if include_types and neg_type not in include_types:
                    continue
                if exclude_types and neg_type in exclude_types:
                    continue

                negatives.append(neg_text)

            if max_negatives is not None:
                negatives = negatives[:max_negatives]

            record = {
                "query": query,
                "pos": [positive] if isinstance(positive, str) else positive,
                "neg": negatives,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["written"] += 1
            stats["neg_counts"].append(len(negatives))

    return stats


def print_stats(stats: dict) -> None:
    """打印转换统计信息。"""
    print(f"转换完成:")
    print(f"  总记录数: {stats['total']}")
    print(f"  写入记录: {stats['written']}")
    print(f"  跳过记录: {stats['skipped']}")

    if stats["neg_counts"]:
        avg_neg = sum(stats["neg_counts"]) / len(stats["neg_counts"])
        print(f"  负样本统计: 平均={avg_neg:.1f}, 最小={min(stats['neg_counts'])}, 最大={max(stats['neg_counts'])}")

    print(f"  负样本类型分布: {dict(stats['type_counts'])}")


class _UnionFind:
    """并查集，用于合并共享 question 的文档组。"""

    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: str, y: str) -> None:
        px, py = self.find(x), self.find(y)
        if px != py:
            self.parent[px] = py


def _load_query_doc_mapping(qa_path: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """从原始 QA 数据集加载 query -> doc_uid 映射和文档组关系。

    Returns:
        query_to_docs: query -> 所有包含该 query 的 doc_uid 列表
        doc_to_group: doc_uid -> 组 ID（共享 question 的文档属于同一组）
    """
    if not qa_path.exists():
        return {}, {}
    with qa_path.open("r", encoding="utf-8") as f:
        qa_data = json.load(f)

    query_to_docs: dict[str, list[str]] = {}
    for doc_item in qa_data:
        doc_uid = (doc_item.get("doc") or {}).get("uid")
        if not doc_uid:
            continue
        for qa in doc_item.get("questions", []):
            query = qa.get("question")
            if query:
                query_to_docs.setdefault(query, []).append(doc_uid)

    uf = _UnionFind()
    for docs in query_to_docs.values():
        if len(docs) > 1:
            for i in range(1, len(docs)):
                uf.union(docs[0], docs[i])

    all_docs = {doc for docs in query_to_docs.values() for doc in docs}
    doc_to_group = {doc: uf.find(doc) for doc in all_docs}

    return query_to_docs, doc_to_group


def split_dataset(
    input_path: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    qa_path: Path | None = None,
) -> dict:
    """将 JSONL 数据集按文档组级别划分为训练/验证/测试集。

    同一文档的所有问答对会被分到同一数据集。
    共享相同 question 的不同文档会被合并为同一组一起划分，确保无数据泄露。
    """
    if train_ratio < 0 or val_ratio < 0 or train_ratio + val_ratio > 1:
        raise ValueError(f"比例参数无效: train={train_ratio}, val={val_ratio}")

    records = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if qa_path is None:
        qa_path = Path("data/qa/tatdqa_dataset_dev.json")
    query_to_docs, doc_to_group = _load_query_doc_mapping(qa_path)

    group_records: dict[str, list[dict]] = {}
    unknown_query_groups: dict[str, str] = {}
    unknown_idx = 0
    for record in records:
        query = record.get("query", "")
        docs = query_to_docs.get(query, [])
        if docs:
            group_id = doc_to_group.get(docs[0], docs[0])
        else:
            if query not in unknown_query_groups:
                unknown_query_groups[query] = f"__unknown_{unknown_idx}"
                unknown_idx += 1
            group_id = unknown_query_groups[query]
        group_records.setdefault(group_id, []).append(record)

    group_ids = list(group_records.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    total_groups = len(group_ids)
    train_group_size = int(total_groups * train_ratio)
    val_group_size = int(total_groups * val_ratio)

    train_groups = group_ids[:train_group_size]
    val_groups = group_ids[train_group_size : train_group_size + val_group_size]
    test_groups = group_ids[train_group_size + val_group_size :]

    def collect_records(group_list: list[str]) -> list[dict]:
        result = []
        for group_id in group_list:
            result.extend(group_records[group_id])
        rng.shuffle(result)
        return result

    train = collect_records(train_groups)
    val = collect_records(val_groups)
    test = collect_records(test_groups)

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, data in [("train", train), ("val", val), ("test", test)]:
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for record in data:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "total": len(records),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "train_docs": len(train_groups),
        "val_docs": len(val_groups),
        "test_docs": len(test_groups),
        "seed": seed,
    }


def cmd_convert(args):
    """执行格式转换命令。"""
    if args.include_types and args.exclude_types:
        raise ValueError("--include-types 和 --exclude-types 不能同时使用")

    include_types = set(args.include_types.split(",")) if args.include_types else None
    exclude_types = set(args.exclude_types.split(",")) if args.exclude_types else None

    stats = convert_to_flagembedding_format(
        input_path=Path(args.input),
        output_path=Path(args.output),
        include_types=include_types,
        exclude_types=exclude_types,
        max_negatives=args.max_negatives,
    )
    print_stats(stats)
    print(f"  输出文件: {args.output}")


def cmd_split(args):
    """执行数据集划分命令。"""
    stats = split_dataset(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    total = stats["total"]
    print("数据集划分完成:")
    print(f"  总记录数: {total}")
    print(f"  训练集: {stats['train']} ({stats['train']/total*100:.1f}%) - {stats['train_docs']} 个文档")
    print(f"  验证集: {stats['val']} ({stats['val']/total*100:.1f}%) - {stats['val_docs']} 个文档")
    print(f"  测试集: {stats['test']} ({stats['test']/total*100:.1f}%) - {stats['test_docs']} 个文档")
    print(f"  随机种子: {stats['seed']}")
    print(f"  输出目录: {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="BGE-M3 训练数据处理工具")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # convert 子命令
    convert_parser = subparsers.add_parser("convert", help="转换 hard_negatives.json 为 FlagEmbedding 格式")
    convert_parser.add_argument("--input", default="data/training/hard_negatives.json", help="输入文件路径")
    convert_parser.add_argument("--output", default="data/training/bge_m3_train.jsonl", help="输出文件路径")
    convert_parser.add_argument("--include-types", help="仅包含指定类型的负样本 (逗号分隔)")
    convert_parser.add_argument("--exclude-types", help="排除指定类型的负样本 (逗号分隔)")
    convert_parser.add_argument("--max-negatives", type=int, help="每条记录的最大负样本数")

    # split 子命令
    split_parser = subparsers.add_parser("split", help="划分数据集为训练/验证/测试集")
    split_parser.add_argument("--input", default="data/training/bge_m3_train.jsonl", help="输入 JSONL 文件路径")
    split_parser.add_argument("--output-dir", default="data/splits", help="输出目录")
    split_parser.add_argument("--train-ratio", type=float, default=0.70, help="训练集比例 (默认: 0.70)")
    split_parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例 (默认: 0.15)")
    split_parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认: 42)")

    args = parser.parse_args()

    if args.command == "convert":
        cmd_convert(args)
    elif args.command == "split":
        cmd_split(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
