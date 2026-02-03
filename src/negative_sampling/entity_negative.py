"""主体维度负样本生成"""
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple, Optional

from .gemini_client import GeminiClient


@dataclass
class EntityNegativeSample:
    """主体维度负样本"""
    text: str
    source_entity: str
    negative_entity: str
    topic: str


STOPWORDS = {
    'what', 'is', 'the', 'in', 'of', 'for', 'to', 'and', 'a', 'an', 'on', 'at',
    'by', 'from', 'was', 'were', 'are', 'as', 'during', 'amount', 'total',
    'did', 'does', 'do', 'please', 'provide', 'show', 'how', 'much', 'which',
    'that', 'this', 'these', 'those'
}

ENTITY_SUFFIXES = {
    'inc', 'incorporated', 'corp', 'corporation', 'co', 'company', 'ltd',
    'limited', 'plc', 'group', 'holdings', 'holding', 'sa', 'nv', 'ag', 'llc'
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
                if not isinstance(raw, str):
                    continue
                text = raw.strip()
                if text and len(text) >= 50:
                    texts.append(re.sub(r'\s+', ' ', text))
        return texts


def _normalize_entity(entity: str) -> str:
    """规范化主体名称用于比较"""
    if not entity:
        return ''
    tokens = re.findall(r'[A-Za-z0-9]+', entity.lower())
    return ''.join(t for t in tokens if t not in ENTITY_SUFFIXES)


def _extract_entity_from_source(source: str) -> str:
    """从文档来源名中提取公司名称 (company-name_year.pdf)"""
    if not source:
        return ''
    base = os.path.basename(source)
    base = re.sub(r'\.[A-Za-z0-9]+$', '', base)
    company_part = base.split('_')[0] if '_' in base else base
    company_part = re.sub(r'[-_]?((19|20)\d{2})$', '', company_part)
    return company_part.replace('-', ' ').replace('_', ' ').strip()


def _infer_doc_source(doc_content: Dict[str, Any], doc_key: Optional[str] = None) -> str:
    """推断文档来源字段"""
    if isinstance(doc_content, dict):
        if 'source' in doc_content and isinstance(doc_content['source'], str):
            return doc_content['source']
        doc_meta = doc_content.get('doc')
        if isinstance(doc_meta, dict) and isinstance(doc_meta.get('source'), str):
            return doc_meta['source']
    return doc_key if isinstance(doc_key, str) else ''


def _heuristic_extract_entity(question: str) -> str:
    """启发式主体抽取（Gemini 失败时兜底）"""
    if not question:
        return ''

    candidates = []
    # 匹配大写开头的词组（公司名常见模式）
    for m in re.finditer(r'\b([A-Z][A-Za-z&]*(?:\s+[A-Z][A-Za-z&]*){0,3})\b', question):
        term = m.group(1).strip()
        if term.lower() not in STOPWORDS:
            candidates.append(term)

    # 匹配股票代码（2-5个大写字母）
    for m in re.finditer(r'\b[A-Z]{2,5}\b', question):
        token = m.group(0)
        if token not in {'FY', 'EPS', 'CEO', 'CFO', 'ROE', 'ROA'}:
            candidates.append(token)

    return max(candidates, key=len) if candidates else ''


def _parse_question_with_gemini(
    question: str,
    gemini_client: GeminiClient
) -> Tuple[str, str]:
    """使用 Gemini 解析问题中的主体和指标"""
    prompt = f"""Extract the company/entity and financial metric from this question.
Return JSON with:
- source_entity: primary company or entity name
- topic: short noun phrase for the financial metric (e.g., 'revenue', 'net income')

Question: {question}"""

    response = gemini_client.generate_json(prompt=prompt)
    if not response.success or not response.text:
        return '', ''

    data = _parse_json_response(response.text)
    source_entity = str(data.get('source_entity', '') or '').strip()
    topic = str(data.get('topic', '') or '').strip()
    return source_entity, topic


def _strip_entity_keywords(keywords: List[str], entity: str) -> List[str]:
    """去除实体名称带来的关键词偏置"""
    entity_tokens = set(_extract_keywords(entity))
    return [kw for kw in keywords if kw not in entity_tokens]


def generate_entity_negatives(
    question: str,
    positive_text: str,
    doc_content: Dict[str, Any],
    corpus: Dict[str, Any],
    markdown_corpus: Dict[str, str],
    gemini_client: GeminiClient,
    num_samples: int = 2
) -> List[EntityNegativeSample]:
    """
    生成主体维度负样本（从其他文档生成）

    Args:
        question: 问题文本
        positive_text: 正样本文本
        doc_content: 当前文档内容（TAT-DQA JSON 格式）
        corpus: 全量文档内容字典 {doc_uid: doc_content}
        markdown_corpus: 全量 Markdown 文档字典 {doc_uid: markdown_text}
        gemini_client: Gemini 客户端
        num_samples: 生成的负样本数量

    Returns:
        主体维度负样本列表
    """
    source_entity, topic = _parse_question_with_gemini(question, gemini_client)

    if not source_entity:
        source_entity = _heuristic_extract_entity(question)

    if not source_entity:
        source_entity = _extract_entity_from_source(_infer_doc_source(doc_content))

    source_entity_norm = _normalize_entity(source_entity)
    topic_keywords = _extract_keywords(topic) if topic else _extract_keywords(question)
    topic_keywords = _strip_entity_keywords(topic_keywords, source_entity)
    positive_keywords = _strip_entity_keywords(
        _extract_keywords(positive_text) if positive_text else [],
        source_entity
    )

    current_doc_source = _infer_doc_source(doc_content)

    # 收集候选负样本: (score, text, negative_entity)
    candidates: List[Tuple[int, str, str]] = []

    for doc_key, other_doc in corpus.items():
        # 跳过当前文档（对象引用比较）
        if other_doc is doc_content:
            continue

        doc_source = _infer_doc_source(other_doc, doc_key)

        # 跳过同源文档
        if current_doc_source and doc_source and doc_source == current_doc_source:
            continue

        negative_entity = _extract_entity_from_source(doc_source)

        # 跳过无法识别主体的文档
        if not negative_entity:
            continue

        # 跳过同一主体的文档
        if source_entity_norm and _normalize_entity(negative_entity) == source_entity_norm:
            continue

        # 获取其他文档的 Markdown 文本
        other_markdown = markdown_corpus.get(doc_key)

        # 从其他文档提取文本（优先使用 Markdown）
        for text in _collect_doc_texts(other_doc, other_markdown):
            score = _keyword_match_score(text, topic_keywords)
            if positive_keywords:
                score += _keyword_match_score(text, positive_keywords)

            if score <= 0:
                continue

            # 优先选择适中长度的文本
            if 20 <= len(text) <= 400:
                score += 1

            candidates.append((score, text, negative_entity))

    # 按分数降序排序
    candidates.sort(key=lambda x: (-x[0], -len(x[1])))

    # 去重选择负样本
    samples = []
    used_entities = set()
    used_texts = set()

    for _, text, neg_entity in candidates:
        norm_entity = _normalize_entity(neg_entity)
        if norm_entity and norm_entity in used_entities:
            continue
        if text in used_texts:
            continue

        samples.append(EntityNegativeSample(
            text=text,
            source_entity=source_entity or '',
            negative_entity=neg_entity or '',
            topic=topic or ''
        ))

        if norm_entity:
            used_entities.add(norm_entity)
        used_texts.add(text)

        if len(samples) >= num_samples:
            break

    return samples
