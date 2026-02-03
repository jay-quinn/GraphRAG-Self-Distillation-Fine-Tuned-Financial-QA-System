"""HTML 表格检测与解析模块"""
from __future__ import annotations

import re
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag

__all__ = [
    "detect_html_tables",
    "parse_html_table",
    "extract_table_context",
]

_TABLE_TAG_RE = re.compile(r"(?is)<\s*(/)?table\b[^>]*>")

_SUPERSCRIPT_MAP = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    "+": "⁺", "-": "⁻", "=": "⁼", "(": "⁽", ")": "⁾",
    "n": "ⁿ", "i": "ⁱ", "*": "*", "†": "†", "‡": "‡",
}

_SUBSCRIPT_MAP = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
    "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
    "+": "₊", "-": "₋", "=": "₌", "(": "₍", ")": "₎",
    "a": "ₐ", "e": "ₑ", "h": "ₕ", "i": "ᵢ", "k": "ₖ",
    "l": "ₗ", "m": "ₘ", "n": "ₙ", "o": "ₒ", "p": "ₚ",
    "s": "ₛ", "t": "ₜ", "x": "ₓ",
}


def detect_html_tables(content: str) -> list[tuple[int, int, str]]:
    """检测 HTML 表格，返回 (start, end, html) 列表"""
    if not content:
        return []

    soup = BeautifulSoup(content, "html.parser")
    tables = soup.find_all("table")
    if not tables:
        return []

    spans = _find_table_spans(content)
    spans = sorted(spans, key=lambda x: x[0])

    results: list[tuple[int, int, str]] = []
    if spans:
        for idx, table in enumerate(tables):
            if idx < len(spans):
                start, end = spans[idx]
                results.append((start, end, content[start:end]))
            else:
                table_html = str(table)
                search_start = results[-1][1] if results else 0
                found = content.find(table_html, search_start)
                if found != -1:
                    end = found + len(table_html)
                    results.append((found, end, content[found:end]))
    else:
        offset = 0
        for table in tables:
            table_html = str(table)
            found = content.find(table_html, offset)
            if found == -1:
                continue
            end = found + len(table_html)
            results.append((found, end, content[found:end]))
            offset = end
    return results


def parse_html_table(html: str) -> dict[str, Any]:
    """解析 HTML 表格结构，处理 colspan/rowspan"""
    soup = BeautifulSoup(html or "", "html.parser")
    table = soup if isinstance(soup, Tag) and soup.name == "table" else soup.find("table")
    if table is None:
        table = soup

    rows = table.find_all("tr")
    if not rows:
        return {"headers": [], "rows": [], "has_merged_cells": False}

    header_rows: list[list[str]] = []
    data_rows: list[list[str]] = []
    has_merged_cells = False

    thead = table.find("thead")
    if thead:
        header_row_tags = thead.find_all("tr")
    else:
        header_row_tags = []
        for row_tag in rows:
            if row_tag.find_all("th", recursive=False):
                header_row_tags.append(row_tag)
            else:
                break
    header_row_ids = {id(tag) for tag in header_row_tags}

    open_spans: list[dict[str, Any] | None] = []

    def consume_span(col_idx: int, row_cells: list[str]) -> None:
        span = open_spans[col_idx]
        if span is None:
            row_cells.append("")
            return
        row_cells.append(span["value"])
        span["remaining"] -= 1
        if span["remaining"] == 0:
            open_spans[col_idx] = None

    def build_row(row_tag: Tag) -> list[str]:
        nonlocal has_merged_cells
        row_cells: list[str] = []
        col_idx = 0

        def advance_to_free() -> None:
            nonlocal col_idx
            while col_idx < len(open_spans) and open_spans[col_idx] is not None:
                consume_span(col_idx, row_cells)
                col_idx += 1

        advance_to_free()
        cell_tags = row_tag.find_all(["td", "th"], recursive=False)
        for cell_tag in cell_tags:
            advance_to_free()
            cell_text = _extract_cell_text(cell_tag)
            colspan = _safe_int(cell_tag.get("colspan"), default=1)
            rowspan = _safe_int(cell_tag.get("rowspan"), default=1)
            colspan = max(colspan, 1)
            rowspan = max(rowspan, 1)
            if colspan > 1 or rowspan > 1:
                has_merged_cells = True

            for _ in range(colspan):
                # 跳过已被 rowspan 占用的列
                while col_idx < len(open_spans) and open_spans[col_idx] is not None:
                    consume_span(col_idx, row_cells)
                    col_idx += 1
                if col_idx >= len(open_spans):
                    open_spans.append(None)
                row_cells.append(cell_text)
                if rowspan > 1:
                    open_spans[col_idx] = {"remaining": rowspan - 1, "value": cell_text}
                col_idx += 1

        while col_idx < len(open_spans):
            consume_span(col_idx, row_cells)
            col_idx += 1

        return row_cells

    for row_tag in rows:
        row_cells = build_row(row_tag)
        if id(row_tag) in header_row_ids:
            header_rows.append(row_cells)
        else:
            data_rows.append(row_cells)

    return {"headers": header_rows, "rows": data_rows, "has_merged_cells": has_merged_cells}


def extract_table_context(content: str, start: int, end: int) -> dict[str, str]:
    """提取表格前 200 字符与后 100 字符上下文"""
    if not content:
        return {"before": "", "after": ""}
    content_len = len(content)
    start = max(0, min(start, content_len))
    end = max(start, min(end, content_len))
    before_start = max(0, start - 200)
    after_end = min(content_len, end + 100)
    return {"before": content[before_start:start], "after": content[end:after_end]}


def _find_table_spans(content: str) -> list[tuple[int, int]]:
    """查找表格标签的起止位置"""
    stack: list[int] = []
    spans: list[tuple[int, int]] = []
    for match in _TABLE_TAG_RE.finditer(content):
        is_close = match.group(1)
        if not is_close:
            stack.append(match.start())
        else:
            if stack:
                start = stack.pop()
                spans.append((start, match.end()))
    if stack:
        end = len(content)
        for start in stack:
            spans.append((start, end))
    return spans


def _safe_int(value: Any, default: int = 1) -> int:
    """安全转换为整数"""
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_superscript(text: str) -> str:
    """转换为上标 Unicode"""
    return "".join(_SUPERSCRIPT_MAP.get(ch, ch) for ch in text)


def _to_subscript(text: str) -> str:
    """转换为下标 Unicode"""
    return "".join(_SUBSCRIPT_MAP.get(ch, ch) for ch in text)


def _normalize_text(text: str) -> str:
    """规范化空白字符"""
    return " ".join(text.split())


def _table_to_text(table_data: dict[str, Any]) -> str:
    """将表格数据转为文本（用于嵌套表格展平）"""
    lines: list[str] = []
    headers = table_data.get("headers") or []
    rows = table_data.get("rows") or []
    if headers and isinstance(headers[0], str):
        headers = [headers]
    for header_row in headers:
        lines.append(" | ".join(cell or "" for cell in header_row))
    for row in rows:
        lines.append(" | ".join(cell or "" for cell in row))
    return " / ".join(line.strip() for line in lines if line.strip())


def _flatten_nested_tables(cell_tag: Tag) -> None:
    """展平嵌套表格"""
    nested_tables = list(cell_tag.find_all("table"))
    for nested in nested_tables:
        nested_info = parse_html_table(str(nested))
        nested_text = _table_to_text(nested_info)
        nested.replace_with(NavigableString(nested_text))


def _replace_inline_tags(cell_tag: Tag) -> None:
    """处理内联标签（sup/sub/br）"""
    for sup in list(cell_tag.find_all("sup")):
        text = sup.get_text(strip=True)
        sup.replace_with(NavigableString(_to_superscript(text)))
    for sub in list(cell_tag.find_all("sub")):
        text = sub.get_text(strip=True)
        sub.replace_with(NavigableString(_to_subscript(text)))
    for br in list(cell_tag.find_all("br")):
        br.replace_with(NavigableString("\n"))


def _extract_cell_text(cell_tag: Tag) -> str:
    """提取单元格文本"""
    _flatten_nested_tables(cell_tag)
    _replace_inline_tags(cell_tag)
    text = cell_tag.get_text(" ", strip=True)
    return _normalize_text(text)
