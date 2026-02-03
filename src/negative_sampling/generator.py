"""负样本生成主流程：整合时间、主体、语义、随机四种策略"""
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from .gemini_client import GeminiClient
from .time_negative import generate_time_negatives
from .entity_negative import generate_entity_negatives
from .semantic_negative import generate_semantic_negatives
from .random_negative import generate_random_negatives


logger = logging.getLogger(__name__)
_WHITESPACE_RE = re.compile(r'\s+')


@dataclass
class HardNegative:
    """负样本"""
    text: str
    type: str  # 'time', 'entity', 'semantic', 'random'


@dataclass
class NegativeSampleResult:
    """负样本生成结果"""
    query: str
    positive: str
    hard_negatives: List[HardNegative]


def _normalize_text(text: Any) -> str:
    """标准化文本用于去重比较"""
    if not isinstance(text, str):
        return ''
    return _WHITESPACE_RE.sub(' ', text.strip())


def _next_seed(seed: Optional[int], offset: int) -> Optional[int]:
    """计算下一个种子值"""
    return seed + offset if seed is not None else None


def _collect_hard_negatives(
    samples: List[Any],
    negative_type: str,
    limit: int,
    used_texts: Set[str],
    positive_norm: str
) -> List[HardNegative]:
    """从样本列表中收集去重后的负样本"""
    if limit <= 0 or not samples:
        return []

    results: List[HardNegative] = []
    for sample in samples:
        original_text = getattr(sample, 'text', '') or ''
        if not isinstance(original_text, str) or not original_text.strip():
            continue
        # 用标准化文本做去重，但保留原始文本
        norm_text = _normalize_text(original_text)
        if not norm_text:
            continue
        if positive_norm and norm_text == positive_norm:
            continue
        if norm_text in used_texts:
            continue

        results.append(HardNegative(text=original_text, type=negative_type))
        used_texts.add(norm_text)
        if len(results) >= limit:
            break

    return results


def generate_negative_samples(
    question: str,
    positive_text: str,
    doc_content: Dict[str, Any],
    doc_uid: str,
    corpus: Dict[str, Any],
    markdown_corpus: Dict[str, str],
    gemini_client: GeminiClient,
    num_per_type: int = 2,
    seed: Optional[int] = None
) -> NegativeSampleResult:
    """
    生成统一格式的负样本结果

    Args:
        question: 问题文本
        positive_text: 正样本文本
        doc_content: 当前文档内容（TAT-DQA JSON 格式）
        doc_uid: 当前文档 UID
        corpus: 全量文档内容字典 {doc_uid: doc_content}
        markdown_corpus: 全量 Markdown 文档字典 {doc_uid: markdown_text}
        gemini_client: Gemini 客户端
        num_per_type: 每个维度的负样本数量（默认 2）
        seed: 随机种子

    Returns:
        NegativeSampleResult 包含 query, positive, hard_negatives
    """
    per_type = max(int(num_per_type), 0)
    if per_type == 0:
        return NegativeSampleResult(query=question, positive=positive_text, hard_negatives=[])

    positive_norm = _normalize_text(positive_text)
    used_texts: Set[str] = set()
    if positive_norm:
        used_texts.add(positive_norm)

    # 时间维度（从当前文档内部生成）
    time_samples = generate_time_negatives(
        question=question,
        positive_text=positive_text,
        doc_content=doc_content,
        doc_uid=doc_uid,
        markdown_corpus=markdown_corpus,
        gemini_client=gemini_client,
        num_samples=per_type
    )
    time_negatives = _collect_hard_negatives(
        time_samples, 'time', per_type, used_texts, positive_norm
    )

    # 主体维度
    entity_samples = generate_entity_negatives(
        question=question,
        positive_text=positive_text,
        doc_content=doc_content,
        corpus=corpus,
        markdown_corpus=markdown_corpus,
        gemini_client=gemini_client,
        num_samples=per_type
    )
    entity_negatives = _collect_hard_negatives(
        entity_samples, 'entity', per_type, used_texts, positive_norm
    )

    # 语义维度（从当前文档内部生成）
    semantic_samples = generate_semantic_negatives(
        question=question,
        positive_text=positive_text,
        doc_content=doc_content,
        doc_uid=doc_uid,
        markdown_corpus=markdown_corpus,
        gemini_client=gemini_client,
        num_samples=per_type
    )
    semantic_negatives = _collect_hard_negatives(
        semantic_samples, 'semantic', per_type, used_texts, positive_norm
    )

    # 计算缺失数量
    missing_time = per_type - len(time_negatives)
    missing_entity = per_type - len(entity_negatives)
    missing_semantic = per_type - len(semantic_negatives)
    missing_total = max(0, missing_time) + max(0, missing_entity) + max(0, missing_semantic)

    if missing_time > 0:
        logger.info("Fallback: time negatives 不足 %d，使用随机负样本填充", missing_time)
    if missing_entity > 0:
        logger.info("Fallback: entity negatives 不足 %d，使用随机负样本填充", missing_entity)
    if missing_semantic > 0:
        logger.info("Fallback: semantic negatives 不足 %d，使用随机负样本填充", missing_semantic)

    # 随机维度 + 填充
    random_needed = per_type + missing_total
    random_negatives: List[HardNegative] = []

    attempts = 0
    remaining = random_needed
    while remaining > 0 and attempts < 3:
        random_samples = generate_random_negatives(
            positive_text=positive_text,
            doc_content=doc_content,
            corpus=corpus,
            markdown_corpus=markdown_corpus,
            num_samples=remaining,
            seed=_next_seed(seed, attempts)
        )
        random_negatives.extend(
            _collect_hard_negatives(
                random_samples, 'random', remaining, used_texts, positive_norm
            )
        )
        remaining = random_needed - len(random_negatives)
        attempts += 1

    if remaining > 0:
        logger.warning("Random negatives 不足: missing=%d", remaining)

    hard_negatives = (
        time_negatives +
        entity_negatives +
        semantic_negatives +
        random_negatives
    )

    return NegativeSampleResult(
        query=question,
        positive=positive_text,
        hard_negatives=hard_negatives
    )
