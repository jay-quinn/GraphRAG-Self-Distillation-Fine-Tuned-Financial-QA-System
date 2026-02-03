"""语义维度负样本生成"""
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple, Optional

from .gemini_client import GeminiClient


@dataclass
class SemanticNegativeSample:
    """语义维度负样本"""
    text: str
    reason: str


STOPWORDS = {
    'what', 'is', 'the', 'in', 'of', 'for', 'to', 'and', 'a', 'an', 'on', 'at',
    'by', 'from', 'was', 'were', 'are', 'as', 'during', 'amount', 'total',
    'did', 'does', 'do', 'please', 'provide', 'show', 'how', 'much', 'which',
    'that', 'this', 'these', 'those'
}


def _parse_json_response(text: str) -> Dict[str, Any]:
    """安全解析 JSON 响应"""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find('{'), text.rfind('}')
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {}


def _extract_keywords(text: str) -> List[str]:
    """提取文本关键词（排除停用词）"""
    tokens = re.findall(r'[A-Za-z0-9]+', text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def _keyword_match_score(text: str, keywords: List[str]) -> int:
    """计算关键词匹配分数"""
    text_lower = text.lower()
    return sum(1 for kw in keywords if re.search(rf'\b{re.escape(kw)}\b', text_lower))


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


def _coerce_bool(value: Any) -> Optional[bool]:
    """将多种格式的布尔值转换为 bool"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        val = value.strip().lower()
        if val in {'true', 'yes', 'y', '1'}:
            return True
        if val in {'false', 'no', 'n', '0'}:
            return False
    return None


def _verify_irrelevance(
    question: str,
    candidate: str,
    gemini_client: GeminiClient
) -> Tuple[bool, str]:
    """使用 Gemini 验证候选段落是否与问题无关"""
    prompt = f"""Determine if the paragraph is relevant to answering the question.
Return JSON with:
- is_related: true if the paragraph can help answer the question
- reason: short explanation

Question: {question}
Paragraph: {candidate}"""

    response = gemini_client.generate_json(prompt=prompt)
    if not response.success or not response.text:
        return False, ''

    data = _parse_json_response(response.text)

    # 尝试多种字段名（显式检查 key 存在，避免 False 被吞掉）
    is_related_raw = None
    for key in ('is_related', 'related', 'relevant'):
        if key in data:
            is_related_raw = data[key]
            break
    is_related = _coerce_bool(is_related_raw)

    if is_related is None:
        is_unrelated_raw = None
        for key in ('is_unrelated', 'unrelated'):
            if key in data:
                is_unrelated_raw = data[key]
                break
        is_unrelated = _coerce_bool(is_unrelated_raw)
        if is_unrelated is None:
            return False, ''
        is_related = not is_unrelated

    reason = str(data.get('reason', '') or '').strip()
    return (not is_related), reason


def generate_semantic_negatives(
    question: str,
    positive_text: str,
    doc_content: Dict[str, Any],
    doc_uid: str,
    markdown_corpus: Dict[str, str],
    gemini_client: GeminiClient,
    num_samples: int = 2
) -> List[SemanticNegativeSample]:
    """
    生成语义维度负样本（从当前文档内部生成）

    Args:
        question: 问题文本
        positive_text: 正样本文本
        doc_content: 当前文档内容（TAT-DQA JSON 格式）
        doc_uid: 当前文档 UID
        markdown_corpus: 全量 Markdown 文档字典 {doc_uid: markdown_text}
        gemini_client: Gemini 客户端
        num_samples: 生成的负样本数量

    Returns:
        语义维度负样本列表
    """
    question_keywords = _extract_keywords(question)
    if not question_keywords or num_samples <= 0:
        return []

    positive_keywords = _extract_keywords(positive_text) if positive_text else []
    min_match = 2 if len(question_keywords) >= 4 else 1

    candidates: List[Tuple[int, int, str]] = []

    # 获取当前文档的 Markdown 文本
    current_markdown = markdown_corpus.get(doc_uid)

    # 从当前文档提取文本（优先使用 Markdown）
    for text in _collect_doc_texts(doc_content, current_markdown):
        if positive_text and text.strip() == positive_text.strip():
            continue

        overlap = _keyword_match_score(text, question_keywords)
        if overlap < min_match:
            continue

        score = overlap
        if positive_keywords:
            score += _keyword_match_score(text, positive_keywords)
        if 20 <= len(text) <= 400:
            score += 1

        candidates.append((score, overlap, text))

    candidates.sort(key=lambda x: (-x[0], -x[1], -len(x[2])))

    samples: List[SemanticNegativeSample] = []
    used_texts = set()
    max_checks = num_samples * 6

    for _, _, text in candidates[:max_checks]:
        if text in used_texts:
            continue
        used_texts.add(text)

        is_unrelated, reason = _verify_irrelevance(question, text, gemini_client)
        if not is_unrelated:
            continue

        samples.append(SemanticNegativeSample(text=text, reason=reason or ''))

        if len(samples) >= num_samples:
            break

    return samples
