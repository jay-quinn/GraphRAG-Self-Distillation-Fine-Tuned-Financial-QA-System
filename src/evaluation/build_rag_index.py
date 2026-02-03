#!/usr/bin/env python3
"""构建 RAG 索引。

使用原始 BGE-M3 和微调 BGE-M3 分别构建索引。
"""
import argparse
import re
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.baseline_rag import BaselineRAG


def load_documents(markdown_dir: Path) -> tuple[list[str], list[str]]:
    """加载 Markdown 文档。

    Returns:
        (documents, doc_ids)
    """
    documents = []
    doc_ids = []

    for md_path in sorted(markdown_dir.glob("*.md")):
        content = md_path.read_text(encoding="utf-8")

        # 移除 YAML front matter
        content = re.sub(r"^---\n.*?\n---\n", "", content, flags=re.DOTALL)
        content = content.strip()

        if content:
            documents.append(content)
            doc_ids.append(md_path.stem)

    return documents, doc_ids


def main():
    parser = argparse.ArgumentParser(description="构建 RAG 索引")
    parser.add_argument("--model-path", required=True, help="BGE-M3 模型路径")
    parser.add_argument("--output-path", required=True, help="输出索引路径")
    parser.add_argument("--markdown-dir", default="data/markdown", help="Markdown 文档目录")
    parser.add_argument("--batch-size", type=int, default=16, help="编码批大小")
    args = parser.parse_args()

    markdown_dir = Path(args.markdown_dir)
    print(f"加载文档: {markdown_dir}")
    documents, doc_ids = load_documents(markdown_dir)
    print(f"加载 {len(documents)} 个文档")

    print(f"初始化模型: {args.model_path}")
    rag = BaselineRAG(args.model_path, use_gpu=True, batch_size=args.batch_size)

    print("构建索引...")
    rag.build_index(documents, doc_ids)

    print(f"保存索引: {args.output_path}")
    rag.save_index(args.output_path)

    print("完成")


if __name__ == "__main__":
    main()
