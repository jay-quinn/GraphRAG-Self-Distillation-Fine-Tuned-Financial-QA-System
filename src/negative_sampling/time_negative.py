"""时间维度负样本生成"""
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple

from .gemini_client import GeminiClient


@dataclass
class TimeNegativeSample:
    """时间维度负样本"""
    text: str
    source_time: str
    negative_time: str
    topic: str


TIME_PATTERN_YEAR = re.compile(r'\b(19|20)\d{2}\b')
TIME_PATTERN_QUARTER = re.compile(r'\bQ([1-4])\s*(?:FY\s*)?((?:19|20)?\d{2})?\b', re.I)
TIME_PATTERN_FY = re.compile(r'\bFY\s*(\d{2,4})\b', re.I)
TIME_PATTERN_RANGE = re.compile(r'\b((?:19|20)\d{2})\s*[-/]\s*((?:19|20)\d{2})\b')

STOPWORDS = {
    'what', 'is', 'the', 'in', 'of', 'for', 'to', 'and', 'a', 'an', 'on', 'at',
    'by', 'from', 'was', 'were', 'are', 'as', 'during', 'amount', 'total',
    'did', 'does', 'do', 'please', 'provide', 'show', 'how', 'much'
}


def _normalize_time(time_str: str) -> str:
    """标准化时间表达式用于比较"""
    if not time_str:
        return ''
    text = time_str.strip().lower()
    text = re.sub(r'\s+', '', text)
    text = text.replace('fiscalyear', 'fy').replace('fiscal', 'fy')
    text = text.replace('year', '').replace('quarter', 'q')

    # 处理季度+两位年份: q121 -> q12021
    # 金融数据通常在 2000-2030 范围内，两位年份 00-30 映射到 2000-2030
    match = re.match(r'^q([1-4])(\d{2})$', text)
    if match:
        q, yy = match.group(1), int(match.group(2))
        year = 2000 + yy if yy <= 30 else 1900 + yy
        text = f"q{q}{year}"

    # 处理 FY 两位年份: fy21 -> fy2021
    match = re.match(r'^fy(\d{2})$', text)
    if match:
        yy = int(match.group(1))
        year = 2000 + yy if yy <= 30 else 1900 + yy
        text = f"fy{year}"

    # 处理纯年份: 提取四位年份作为标准形式
    match = re.search(r'(19|20)\d{2}', text)
    if match and text == match.group(0):
        return text

    return text


def _extract_times(text: str) -> List[str]:
    """从文本中提取时间表达式"""
    if not text:
        return []

    times = []
    seen = set()

    def add_time(t: str):
        norm = _normalize_time(t)
        if norm and norm not in seen:
            seen.add(norm)
            times.append(t)

    for m in TIME_PATTERN_QUARTER.finditer(text):
        q, y = m.group(1), m.group(2)
        add_time(f"Q{q} {y}" if y else f"Q{q}")

    for m in TIME_PATTERN_FY.finditer(text):
        add_time(f"FY{m.group(1)}")

    for m in TIME_PATTERN_RANGE.finditer(text):
        add_time(f"{m.group(1)}-{m.group(2)}")

    for m in TIME_PATTERN_YEAR.finditer(text):
        add_time(m.group(0))

    return times


def _extract_keywords(text: str) -> List[str]:
    """提取文本关键词（排除停用词）"""
    tokens = re.findall(r'[A-Za-z0-9]+', text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def _keyword_match_score(text: str, keywords: List[str]) -> int:
    """计算关键词匹配分数（使用词边界匹配）"""
    text_lower = text.lower()
    score = 0
    for kw in keywords:
        if re.search(rf'\b{re.escape(kw)}\b', text_lower):
            score += 1
    return score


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


def _parse_question_with_gemini(
    question: str,
    gemini_client: GeminiClient
) -> Tuple[str, List[str], str]:
    """使用 Gemini 解析问题中的时间和主题"""
    prompt = f"""Extract time reference(s) and topic from this financial question.
Return JSON with:
- source_time: primary time expression (most specific if multiple)
- time_expressions: list of all time expressions
- topic: short noun phrase (e.g., 'revenue', 'net income')

Question: {question}"""

    response = gemini_client.generate_json(prompt=prompt)
    if not response.success or not response.text:
        return '', [], ''

    data = _parse_json_response(response.text)
    source_time = str(data.get('source_time', '') or '').strip()
    time_exprs = data.get('time_expressions') or []
    if isinstance(time_exprs, str):
        time_exprs = [time_exprs]
    time_exprs = [str(t).strip() for t in time_exprs if str(t).strip()]
    topic = str(data.get('topic', '') or '').strip()

    return source_time, time_exprs, topic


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
        texts = []
        if not doc_content:
            return texts

        pages = doc_content.get('pages', [])
        if not pages and 'blocks' in doc_content:
            pages = [doc_content]

        for page in pages:
            for block in page.get('blocks', []):
                text = block.get('text', '').strip()
                if text and len(text) >= 50:
                    texts.append(re.sub(r'\s+', ' ', text))

        return texts


def generate_time_negatives(
    question: str,
    positive_text: str,
    doc_content: Dict,
    doc_uid: str,
    markdown_corpus: Dict[str, str],
    gemini_client: GeminiClient,
    num_samples: int = 2
) -> List[TimeNegativeSample]:
    """
    生成时间维度负样本（从当前文档内部生成）

    Args:
        question: 问题文本
        positive_text: 正样本文本
        doc_content: 文档内容（TAT-DQA JSON 格式）
        doc_uid: 当前文档 UID
        markdown_corpus: 全量 Markdown 文档字典 {doc_uid: markdown_text}
        gemini_client: Gemini 客户端
        num_samples: 生成的负样本数量

    Returns:
        时间维度负样本列表
    """
    source_time, time_exprs, topic = _parse_question_with_gemini(question, gemini_client)

    if not source_time:
        fallback = _extract_times(question)
        if fallback:
            source_time = fallback[0]
            time_exprs = time_exprs or fallback

    # 如果无法解析出任何时间，返回空列表
    if not source_time and not time_exprs:
        return []

    source_time_norms = {_normalize_time(t) for t in [source_time] + time_exprs if t}
    topic_keywords = _extract_keywords(topic) if topic else _extract_keywords(question)
    positive_keywords = _extract_keywords(positive_text) if positive_text else []

    candidates: List[Tuple[int, str, str]] = []

    # 获取当前文档的 Markdown 文本
    current_markdown = markdown_corpus.get(doc_uid)

    # 从当前文档提取文本（优先使用 Markdown）
    for text in _collect_doc_texts(doc_content, current_markdown):
        text_times = _extract_times(text)
        if not text_times:
            continue

        neg_time = None
        for t in text_times:
            if _normalize_time(t) not in source_time_norms:
                neg_time = t
                break
        if not neg_time:
            continue

        score = _keyword_match_score(text, topic_keywords)
        if positive_keywords:
            score += _keyword_match_score(text, positive_keywords)
        if 20 <= len(text) <= 400:
            score += 1

        candidates.append((score, text, neg_time))

    candidates.sort(key=lambda x: (-x[0], -len(x[1])))

    samples = []
    used_times = set()

    for _, text, neg_time in candidates:
        norm = _normalize_time(neg_time)
        if norm in used_times:
            continue

        samples.append(TimeNegativeSample(
            text=text,
            source_time=source_time or '',
            negative_time=neg_time,
            topic=topic or ''
        ))
        used_times.add(norm)

        if len(samples) >= num_samples:
            break

    return samples
