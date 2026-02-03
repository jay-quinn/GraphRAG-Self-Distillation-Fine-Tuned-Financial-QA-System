#!/usr/bin/env python3
"""负样本生成运行脚本：为 TAT-DQA 数据集生成 hard negatives"""
from __future__ import annotations

import argparse
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from src.negative_sampling.checkpoint import CheckpointManager
from src.negative_sampling.generator import NegativeSampleResult, generate_negative_samples
from src.negative_sampling.gemini_client import GeminiClient


DATASET_PATH = Path("data/qa/tatdqa_dataset_dev.json")
DOC_DIR = Path("data/doc/dev")
MARKDOWN_DIR = Path("data/markdown")
OUTPUT_PATH = Path("data/training/hard_negatives.json")
CHECKPOINT_PATH = Path("data/training/cache/hard_negatives_checkpoint.jsonl")

_FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\n\n?", re.DOTALL)

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _strip_frontmatter(content: str) -> str:
    if not content.startswith("---"):
        return content
    return _FRONTMATTER_RE.sub("", content, count=1)


def _build_block_text_index(doc_content: Dict[str, Any]) -> Dict[str, str]:
    """构建 block_id -> text 的索引"""
    index: Dict[str, str] = {}
    pages = doc_content.get("pages", [])
    if not pages and "blocks" in doc_content:
        pages = [doc_content]
    for page in pages:
        for block in page.get("blocks", []):
            block_id = block.get("uuid")
            text = block.get("text")
            if isinstance(block_id, str) and isinstance(text, str):
                index[block_id] = text
    return index


def _extract_span_text(block_text: str, span: Tuple[int, int]) -> str:
    """从 block 文本中提取指定范围的片段"""
    if not block_text:
        return ""
    start, end = span
    start = max(0, start)
    if end <= start or start >= len(block_text):
        return ""
    end = min(end, len(block_text))
    snippet = block_text[start:end]
    # 处理百分号等后缀
    if end < len(block_text) and block_text[end] == "%":
        snippet += "%"
    return snippet.strip()


def _build_fuzzy_pattern(span_text: str) -> str:
    """构建模糊匹配正则"""
    parts = [p for p in re.split(r"\s+", span_text.strip()) if p]
    if not parts:
        return ""
    return r"\s+".join(re.escape(p) for p in parts)


def _line_at(text: str, pos: int) -> Tuple[str, int]:
    """获取指定位置所在的行"""
    line_start = text.rfind("\n", 0, pos) + 1
    line_end = text.find("\n", pos)
    if line_end == -1:
        line_end = len(text)
    return text[line_start:line_end].strip(), line_start


def _find_line_for_span(markdown_body: str, span_text: str) -> Optional[Tuple[str, int]]:
    """在 markdown 中查找包含 span_text 的行"""
    if not markdown_body or not span_text:
        return None

    # 精确匹配
    idx = markdown_body.find(span_text)
    if idx != -1:
        line, pos = _line_at(markdown_body, idx)
        return (line, pos) if line else None

    # 忽略大小写
    lower = markdown_body.lower()
    idx = lower.find(span_text.lower())
    if idx != -1:
        line, pos = _line_at(markdown_body, idx)
        return (line, pos) if line else None

    # 模糊匹配
    pattern = _build_fuzzy_pattern(span_text)
    if pattern:
        match = re.search(pattern, markdown_body, flags=re.IGNORECASE)
        if match:
            line, pos = _line_at(markdown_body, match.start())
            return (line, pos) if line else None

    # 数字匹配
    if re.fullmatch(r"\d+(?:\.\d+)?", span_text):
        match = re.search(rf"\b{re.escape(span_text)}\s*%?\b", markdown_body)
        if match:
            line, pos = _line_at(markdown_body, match.start())
            return (line, pos) if line else None

    return None


def _extract_positive_text(
    markdown_body: str,
    block_mapping: Any,
    block_text_index: Dict[str, str],
) -> str:
    """从 block_mapping 提取正样本文本"""
    if not isinstance(block_mapping, list) or not block_mapping:
        return ""

    found_lines: List[Tuple[int, str]] = []
    seen_lines: Set[str] = set()
    fallback_snippets: List[str] = []

    for entry in block_mapping:
        if not isinstance(entry, dict):
            continue
        for block_id, span in entry.items():
            if block_id not in block_text_index:
                continue
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                continue
            start, end = span
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            snippet = _extract_span_text(block_text_index[block_id], (start, end))
            if not snippet:
                continue
            match = _find_line_for_span(markdown_body, snippet)
            if match:
                line, pos = match
                if line and line not in seen_lines:
                    found_lines.append((pos, line))
                    seen_lines.add(line)
            elif snippet not in fallback_snippets:
                fallback_snippets.append(snippet)

    if found_lines:
        found_lines.sort(key=lambda item: item[0])
        return "\n".join(line for _, line in found_lines)

    if fallback_snippets:
        return " ".join(fallback_snippets)

    return ""


def _iter_questions(dataset: List[Dict[str, Any]]) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """遍历数据集中的所有问答对"""
    for doc in dataset:
        doc_meta = doc.get("doc") or {}
        doc_uid = doc_meta.get("uid")
        if not isinstance(doc_uid, str) or not doc_uid:
            continue
        questions = doc.get("questions", [])
        if not isinstance(questions, list):
            continue
        for qa in questions:
            if isinstance(qa, dict):
                yield doc_uid, qa


def _serialize_result(result: NegativeSampleResult) -> dict:
    """序列化结果为字典"""
    return {
        "query": result.query,
        "positive": result.positive,
        "hard_negatives": [
            {"text": item.text, "type": item.type}
            for item in result.hard_negatives
        ],
    }


@dataclass
class TaskItem:
    """待处理任务"""
    doc_uid: str
    question: str
    positive_text: str
    doc_content: Dict[str, Any]
    item_seed: Optional[int]


def _process_single_item(
    task: TaskItem,
    corpus: Dict[str, Any],
    markdown_corpus: Dict[str, str],
    gemini_client: GeminiClient,
    num_per_type: int,
) -> Optional[NegativeSampleResult]:
    """处理单个任务（线程安全）"""
    try:
        return generate_negative_samples(
            question=task.question,
            positive_text=task.positive_text,
            doc_content=task.doc_content,
            doc_uid=task.doc_uid,
            corpus=corpus,
            markdown_corpus=markdown_corpus,
            gemini_client=gemini_client,
            num_per_type=num_per_type,
            seed=task.item_seed,
        )
    except Exception as e:
        logging.warning("处理失败: %s - %s", task.question[:30], e)
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="为 TAT-DQA 生成 hard negatives")
    parser.add_argument("--num-per-type", type=int, default=2, help="每种类型负样本数量")
    parser.add_argument("--batch-size", type=int, default=100, help="批量保存大小")
    parser.add_argument("--concurrency", type=int, default=100, help="并发数量")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否从断点恢复",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"数据集不存在: {DATASET_PATH}")

    dataset = _load_json(DATASET_PATH)
    if not isinstance(dataset, list):
        raise ValueError("TAT-DQA 数据集格式错误：预期为 list")

    # 收集所有文档 UID
    doc_uids = sorted({
        (doc.get("doc") or {}).get("uid")
        for doc in dataset
        if isinstance((doc.get("doc") or {}).get("uid"), str)
    })

    # 加载文档 JSON 作为 corpus（用于 block_mapping 正样本提取）
    corpus: Dict[str, Any] = {}
    for doc_uid in doc_uids:
        doc_path = DOC_DIR / f"{doc_uid}.json"
        if not doc_path.exists():
            logger.warning("缺少文档 JSON: %s", doc_path)
            continue
        corpus[doc_uid] = _load_json(doc_path)

    if not corpus:
        raise ValueError("未加载到任何文档 JSON")

    logger.info("加载了 %d 个文档 JSON", len(corpus))

    # 加载 Markdown 文件用于负样本生成
    markdown_corpus: Dict[str, str] = {}
    for doc_uid in doc_uids:
        md_path = MARKDOWN_DIR / f"{doc_uid}.md"
        if md_path.exists():
            markdown_corpus[doc_uid] = _strip_frontmatter(md_path.read_text(encoding="utf-8"))
        else:
            logger.warning("缺少文档 Markdown: %s", md_path)

    logger.info("加载了 %d 个文档 Markdown", len(markdown_corpus))

    # 初始化 Gemini 客户端
    gemini_client = GeminiClient()

    # 断点管理
    checkpoint_manager = CheckpointManager(str(CHECKPOINT_PATH))
    if args.resume:
        processed_queries = checkpoint_manager.get_processed_queries()
        logger.info("从断点恢复，已处理 %d 条", len(processed_queries))
    else:
        checkpoint_manager.clear_checkpoint()
        processed_queries: Set[str] = set()

    # 预加载 markdown 和 block 索引
    markdown_cache: Dict[str, str] = {}
    block_index_cache: Dict[str, Dict[str, str]] = {}
    for doc_uid in corpus:
        md_path = MARKDOWN_DIR / f"{doc_uid}.md"
        if md_path.exists():
            markdown_cache[doc_uid] = _strip_frontmatter(md_path.read_text(encoding="utf-8"))
        else:
            markdown_cache[doc_uid] = ""
        block_index_cache[doc_uid] = _build_block_text_index(corpus[doc_uid])

    # 构建任务列表
    tasks: List[TaskItem] = []
    skipped = 0
    task_idx = 0

    for doc_uid, qa in _iter_questions(dataset):
        question = qa.get("question")
        if not isinstance(question, str) or not question.strip():
            skipped += 1
            continue

        if args.resume and question in processed_queries:
            continue

        doc_content = corpus.get(doc_uid)
        if not doc_content:
            skipped += 1
            continue

        positive_text = _extract_positive_text(
            markdown_cache.get(doc_uid, ""),
            qa.get("block_mapping", []),
            block_index_cache.get(doc_uid, {}),
        )

        if not positive_text:
            skipped += 1
            continue

        item_seed = args.seed + task_idx if args.seed is not None else None
        tasks.append(TaskItem(
            doc_uid=doc_uid,
            question=question,
            positive_text=positive_text,
            doc_content=doc_content,
            item_seed=item_seed,
        ))
        task_idx += 1

    total_tasks = len(tasks)
    logger.info("待处理任务: %d, 跳过: %d, 并发: %d", total_tasks, skipped, args.concurrency)

    if total_tasks == 0:
        logger.info("无待处理任务")
        return

    # 并发处理
    results: List[NegativeSampleResult] = []
    results_lock = threading.Lock()
    completed_count = 0

    def save_batch():
        nonlocal results
        with results_lock:
            if results:
                checkpoint_manager.save_checkpoint(results)
                logger.info("保存 checkpoint: %d 条", len(results))
                results = []

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {
            executor.submit(
                _process_single_item, task, corpus, markdown_corpus, gemini_client, args.num_per_type
            ): task
            for task in tasks
        }

        for future in as_completed(futures):
            result = future.result()
            if result:
                with results_lock:
                    results.append(result)
                    completed_count += 1
                    if len(results) >= args.batch_size:
                        checkpoint_manager.save_checkpoint(results)
                        logger.info("保存 checkpoint: %d 条, 进度: %d/%d", len(results), completed_count, total_tasks)
                        results = []
            else:
                completed_count += 1

            if completed_count % 100 == 0:
                logger.info("进度: %d/%d", completed_count, total_tasks)

    # 保存剩余
    if results:
        checkpoint_manager.save_checkpoint(results)
        logger.info("保存最终 checkpoint: %d 条", len(results))

    # 合并输出
    all_results = checkpoint_manager.load_checkpoint()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump([_serialize_result(r) for r in all_results], f, ensure_ascii=False, indent=2)

    logger.info("完成: total=%d output=%s", len(all_results), OUTPUT_PATH)


if __name__ == "__main__":
    main()
