"""随机负样本生成"""
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Any, Optional


@dataclass
class RandomNegativeSample:
    """随机负样本"""
    text: str


def _collect_doc_texts(doc_content: Dict[str, Any], markdown_text: str = None) -> List[str]:
    """
    从 Markdown 文本或 JSON 文档中收集文本段落

    Args:
        doc_content: JSON 文档（保留用于兼容性）
        markdown_text: Markdown 格式的文档文本

    Returns:
        段落列表（过滤后长度 >= 50 字符）
    """
    if markdown_text:
        # 使用 Markdown 文本，按段落分割
        paragraphs = []
        current_paragraph = []

        for line in markdown_text.split('\n'):
            line = line.strip()

            # 跳过 Markdown 标题标记（保留标题内容）
            if line.startswith('#'):
                line = line.lstrip('#').strip()

            if not line:
                # 空行表示段落结束
                if current_paragraph:
                    para_text = ' '.join(current_paragraph)
                    if len(para_text) >= 50:  # 应用 50 字符阈值
                        paragraphs.append(para_text)
                    current_paragraph = []
            else:
                current_paragraph.append(line)

        # 添加最后一个段落
        if current_paragraph:
            para_text = ' '.join(current_paragraph)
            if len(para_text) >= 50:
                paragraphs.append(para_text)

        return paragraphs
    else:
        # 回退到 JSON（兼容性）
        if not doc_content:
            return []

        pages = doc_content.get('pages', [])
        if not pages and 'blocks' in doc_content:
            pages = [doc_content]

        texts = []
        for page in pages:
            for block in page.get('blocks', []):
                raw = block.get('text')
                if isinstance(raw, str) and raw.strip() and len(raw.strip()) >= 50:
                    texts.append(re.sub(r'\s+', ' ', raw.strip()))
        return texts


def _infer_doc_source(doc_content: Dict[str, Any], doc_key: Optional[str] = None) -> str:
    """推断文档来源字段"""
    if isinstance(doc_content, dict):
        if 'source' in doc_content and isinstance(doc_content['source'], str):
            return doc_content['source']
        doc_meta = doc_content.get('doc')
        if isinstance(doc_meta, dict) and isinstance(doc_meta.get('source'), str):
            return doc_meta['source']
    return doc_key if isinstance(doc_key, str) else ''


def generate_random_negatives(
    positive_text: str,
    doc_content: Dict[str, Any],
    corpus: Dict[str, Any],
    markdown_corpus: Dict[str, str],
    num_samples: int = 2,
    seed: Optional[int] = None
) -> List[RandomNegativeSample]:
    """
    生成随机负样本（从其他文档生成）

    Args:
        positive_text: 正样本文本
        doc_content: 当前文档内容（TAT-DQA JSON 格式）
        corpus: 全量文档内容字典 {doc_uid: doc_content}
        markdown_corpus: 全量 Markdown 文档字典 {doc_uid: markdown_text}
        num_samples: 生成的负样本数量
        seed: 随机种子（固定种子保证可复现）

    Returns:
        随机负样本列表
    """
    if num_samples <= 0 or not corpus:
        return []

    # 使用局部随机生成器，避免污染全局状态
    rng = random.Random(seed)

    # 查找当前文档的 key
    current_doc_key = None
    for doc_key, doc in corpus.items():
        if doc is doc_content:
            current_doc_key = doc_key
            break

    current_doc_source = _infer_doc_source(doc_content, current_doc_key)
    # 对正样本文本做空白折叠，与候选文本处理一致
    positive_norm = re.sub(r'\s+', ' ', positive_text.strip()) if isinstance(positive_text, str) else ''

    candidates: List[str] = []
    seen = set()

    # 按 key 排序保证确定性
    for doc_key, other_doc in sorted(corpus.items(), key=lambda kv: str(kv[0])):
        if other_doc is doc_content:
            continue
        if current_doc_key is not None and doc_key == current_doc_key:
            continue

        other_source = _infer_doc_source(other_doc, doc_key)
        if current_doc_source and other_source and other_source == current_doc_source:
            continue

        # 获取其他文档的 Markdown 文本
        other_markdown = markdown_corpus.get(doc_key)

        # 从其他文档提取文本（优先使用 Markdown）
        for text in _collect_doc_texts(other_doc, other_markdown):
            if positive_norm and text == positive_norm:
                continue
            if text in seen:
                continue
            seen.add(text)
            candidates.append(text)

    if not candidates:
        return []

    if len(candidates) <= num_samples:
        return [RandomNegativeSample(text=text) for text in candidates]

    sampled = rng.sample(candidates, k=num_samples)
    return [RandomNegativeSample(text=text) for text in sampled]
