"""Gemini API 表格转换模块"""
from __future__ import annotations

import logging
import os
import time
from typing import Iterable, Optional

import google.generativeai as genai

from .html_table_parser import parse_html_table

__all__ = ["TableToNaturalLanguageConverter"]

logger = logging.getLogger(__name__)

_MISSING_NOT_PROVIDED = "Data not provided"
_MISSING_NOT_APPLICABLE = "N/A"

_PROMPT_TEMPLATE = """You are a financial data analysis expert. Please convert the following HTML table into a natural language description.

**Key Requirements**:
1. **Header Semantic Analysis**: Carefully analyze header rows to identify:
   - Time dimensions (years like 2019/2018, quarters like Q1/Q2, fiscal years like FY2019)
   - Metric types (Revenue, Gross profit, Operating margin, etc.)
   - Unit information ($ million, %, cents, etc.)
   - If there are multi-level headers (colspan/rowspan), understand their hierarchical relationships

2. **Explicit Entity Relationships**: Clearly express in the description:
   - Company/entity name (if available in context)
   - Financial metric names and their values
   - Corresponding time periods
   - Change trends (e.g., YoY increase/decrease)

3. **Numerical Precision**:
   - Preserve all original values, do not round
   - Preserve unit information
   - If there are percentage changes, explicitly state them

4. **Output Format**:
   - Use complete declarative sentences
   - Group descriptions logically (by metric type or chronological order)
   - Do not use list format, use natural paragraphs

{chunk_hint}**Context (text before and after the table)**:
{context}

**Table Content**:
{table_text}

Please output the natural language description directly, without any explanation or preamble."""


class TableToNaturalLanguageConverter:
    """将 HTML 表格转换为自然语言描述"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.0-flash",
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        timeout_seconds: int = 60,
        max_retries: int = 2,
        retry_interval_seconds: int = 2,
        chunk_size: int = 20,
    ) -> None:
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("缺少 GOOGLE_API_KEY 环境变量")

        genai.configure(api_key=self.api_key)

        self.model_name = model_name
        self.model = genai.GenerativeModel(self.model_name)
        self.generation_config = genai.types.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_interval_seconds = retry_interval_seconds
        self.chunk_size = max(1, chunk_size)

    def convert(
        self,
        table_html: str,
        context_before: str = "",
        context_after: str = "",
    ) -> str:
        """将 HTML 表格转换为自然语言描述，失败或超时则返回原始 HTML"""
        if not table_html:
            return table_html

        table_data = parse_html_table(table_html)
        headers = self._normalize_rows(table_data.get("headers") or [])
        rows = self._normalize_rows(table_data.get("rows") or [])
        if not rows:
            return table_html

        context = f"Before: {context_before}\nAfter: {context_after}" if context_before or context_after else "(no context)"
        chunks = list(self._chunk_rows(rows))
        outputs: list[str] = []

        for idx, chunk in enumerate(chunks, 1):
            table_text = self._format_table_text(headers, chunk)
            chunk_hint = f"This is chunk {idx}/{len(chunks)} of the table.\n\n" if len(chunks) > 1 else ""
            prompt = _PROMPT_TEMPLATE.format(
                chunk_hint=chunk_hint,
                context=context,
                table_text=table_text,
            )
            text, timed_out = self._generate_with_retry(prompt)
            if timed_out:
                logger.warning("Gemini API 超时，保留原始 HTML")
                return table_html
            if not text:
                logger.warning("Gemini API 返回空结果，保留原始 HTML")
                return table_html
            outputs.append(text.strip())

        return "\n\n".join(outputs).strip()

    def _generate_with_retry(self, prompt: str) -> tuple[Optional[str], bool]:
        """调用 Gemini API，返回 (文本, 是否超时)"""
        attempt = 0
        while True:
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config=self.generation_config,
                    request_options={"timeout": self.timeout_seconds},
                )
                return getattr(response, "text", None), False
            except Exception as exc:
                if self._is_timeout_error(exc):
                    return None, True

                if attempt >= self.max_retries:
                    logger.warning(f"Gemini API 调用失败: {exc}")
                    return None, False

                if self._is_rate_limit_error(exc):
                    delay = min(2 * (2 ** attempt), 8)
                    logger.info(f"遇到速率限制，等待 {delay} 秒后重试")
                else:
                    delay = self.retry_interval_seconds
                    logger.info(f"API 调用失败，等待 {delay} 秒后重试: {exc}")
                time.sleep(delay)
                attempt += 1

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        message = str(exc)
        return "429" in message or "Resource exhausted" in message

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return isinstance(exc, TimeoutError) or "timeout" in message or "deadline" in message

    def _chunk_rows(self, rows: list[list[str]]) -> Iterable[list[list[str]]]:
        """将大表格按行分块"""
        if len(rows) <= self.chunk_size:
            yield rows
            return
        for start in range(0, len(rows), self.chunk_size):
            yield rows[start : start + self.chunk_size]

    def _normalize_rows(self, rows: list[list[str]]) -> list[list[str]]:
        """规范化行数据"""
        return [[self._normalize_cell_value(cell) for cell in row] for row in rows]

    def _normalize_cell_value(self, value: Optional[str]) -> str:
        """规范化单元格值，处理缺失值"""
        if value is None:
            return _MISSING_NOT_PROVIDED
        stripped = value.strip()
        if not stripped:
            return _MISSING_NOT_PROVIDED
        upper = stripped.upper()
        if stripped in {"—", "-", "–"} or upper in {"N/A", "NA", "N.A."}:
            return _MISSING_NOT_APPLICABLE
        return stripped

    @staticmethod
    def _format_table_text(headers: list[list[str]], rows: list[list[str]]) -> str:
        """Format table as text"""
        lines: list[str] = []
        if headers:
            lines.append("Headers:")
            for idx, header in enumerate(headers, 1):
                lines.append(f"  Row {idx}: " + " | ".join(header))
        else:
            lines.append("Headers: (none)")

        lines.append("Data rows:")
        for row in rows:
            lines.append("  " + " | ".join(row))
        return "\n".join(lines)
