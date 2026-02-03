"""CoT Prompt 构建器 - 用于金融问答的 Chain-of-Thought 提示模板。"""
from __future__ import annotations

import re
from typing import Any

SYSTEM_PROMPT = """You are a financial QA assistant. Use ONLY the provided context to answer.
Reason step by step, verify calculations, and track units carefully.
Write your reasoning inside <analysis>...</analysis>.
Write the final answer inside <answer>...</answer> with no extra text.
If the answer is not in the context, output <answer>Unknown</answer>."""

USER_TEMPLATE = """Context:
{context}

Question: {question}

Answer type: {answer_type}
Type-specific instructions:
{type_instructions}

Output format:
- Put reasoning in <analysis>...</analysis>.
- Put the final answer in <answer>...</answer> only."""

TYPE_INSTRUCTIONS = {
    "span": (
        "Return the exact text span from the context.\n"
        "Do not paraphrase or change casing/punctuation."
    ),
    "multi-span": (
        "Return all answer spans exactly as in the context.\n"
        "Separate each span with a comma and a single space."
    ),
    "arithmetic": (
        "Compute the numeric result from the context.\n"
        "Final answer must be a number with exactly 2 decimal places and no commas."
    ),
    "count": (
        "Count the relevant items from the context.\n"
        "Final answer must be an integer with no decimals."
    ),
}

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<(?:answer|final|response)>(.*?)</(?:answer|final|response)>", re.IGNORECASE | re.DOTALL)
_ANSWER_LINE_RE = re.compile(r"(?i)\banswer\s*:\s*(.+)")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*|\.\d+")
_INT_RE = re.compile(r"[-+]?\d+")


def build_messages(
    question: str,
    contexts: list[dict],
    answer_type: str,
    max_chars: int = 1500,
) -> list[dict[str, str]]:
    """构建 CoT 格式的 messages 列表。"""
    context_text = _format_contexts(contexts, max_chars)
    type_inst = TYPE_INSTRUCTIONS.get(answer_type, "Follow the answer format for this type.")

    user_content = USER_TEMPLATE.format(
        context=context_text,
        question=question,
        answer_type=answer_type,
        type_instructions=type_inst,
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _format_contexts(contexts: list[dict], max_chars: int) -> str:
    """格式化检索到的上下文。"""
    if not contexts:
        return "None"
    parts = []
    for i, ctx in enumerate(contexts, 1):
        text = ctx.get("text", "")[:max_chars]
        parts.append(f"[{i}] {text}")
    return "\n\n".join(parts)


def extract_answer(text: str, answer_type: str) -> str:
    """从模型输出中提取答案。

    策略:
    1. 优先匹配 <answer>...</answer> 标签
    2. 回退匹配其他标签 (<final>, <response>)
    3. 匹配 "Answer: xxx" 格式
    4. 取最后一行非空内容
    """
    if not text:
        return ""

    candidate = _extract_tag(text, _ANSWER_RE)
    if candidate is None:
        candidate = _extract_tag(text, _TAG_RE)
    if candidate is None:
        candidate = _extract_answer_line(text)
    if candidate is None:
        candidate = _last_nonempty_line(text)

    candidate = re.sub(r"</?[^>]+>", "", candidate).strip()
    return _format_answer(candidate, answer_type)


def _extract_tag(text: str, pattern: re.Pattern) -> str | None:
    match = pattern.search(text)
    return match.group(1) if match else None


def _extract_answer_line(text: str) -> str | None:
    match = _ANSWER_LINE_RE.search(text)
    return match.group(1) if match else None


def _last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        if line.strip():
            return line.strip()
    return text.strip()


def _format_answer(raw: str, answer_type: str) -> str:
    """根据答案类型格式化答案。"""
    atype = (answer_type or "").strip().lower()

    if atype == "arithmetic":
        return _format_arithmetic(raw)
    if atype == "count":
        return _format_count(raw)
    if atype == "multi-span":
        return _format_multi_span(raw)
    return raw.strip()


def _format_arithmetic(raw: str) -> str:
    """格式化数值答案为 2 位小数。"""
    if not raw:
        return ""
    # 处理括号负数: (123) 或 ( 123 ) -> -123
    processed = re.sub(r"\(\s*(\d[\d,]*\.?\d*)\s*\)", r"-\1", raw)
    match = _NUM_RE.search(processed)
    if not match:
        return raw.strip()
    try:
        value = float(match.group(0).replace(",", ""))
        return f"{value:.2f}"
    except ValueError:
        return raw.strip()


def _format_count(raw: str) -> str:
    """格式化计数答案为整数。"""
    if not raw:
        return ""
    match = _INT_RE.search(raw.replace(",", ""))
    if not match:
        return raw.strip()
    try:
        return str(int(match.group(0)))
    except ValueError:
        return raw.strip()


def _format_multi_span(raw: str) -> str:
    """格式化多段答案为逗号分隔。"""
    if not raw:
        return ""
    # 只按逗号和换行分隔，避免破坏含 / 或 and 的合法文本
    parts = re.split(r"[,\n]+", raw)
    cleaned = [p.strip() for p in parts if p.strip()]
    return ", ".join(cleaned) if cleaned else raw.strip()
