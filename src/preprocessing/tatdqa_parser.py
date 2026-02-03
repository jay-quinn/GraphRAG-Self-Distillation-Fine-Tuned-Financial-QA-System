"""TAT-DQA JSON 文档解析器"""
import json
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class TextBlock:
    """文本块"""
    text: str
    bbox: List[int]
    uuid: str
    order: int = 0


@dataclass
class TableCell:
    """表格单元格"""
    text: str
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1


@dataclass
class Table:
    """表格"""
    cells: List[TableCell]
    bbox: List[int]
    uuid: str


@dataclass
class DocumentPage:
    """文档页面"""
    page_num: int
    blocks: List[TextBlock] = field(default_factory=list)
    tables: List[Table] = field(default_factory=list)
    bbox: List[int] = field(default_factory=list)


@dataclass
class ParsedDocument:
    """解析后的文档"""
    doc_uid: str
    pages: List[DocumentPage]
    source_path: str


class TATDQAParser:
    """TAT-DQA JSON 文档解析器"""

    def parse_json(self, json_path: str) -> ParsedDocument:
        """解析 TAT-DQA JSON 文件"""
        json_path = Path(json_path)
        doc_uid = json_path.stem

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        pages = []
        for page_idx, page_data in enumerate(data.get("pages", [])):
            page = self._parse_page(page_idx, page_data)
            pages.append(page)

        return ParsedDocument(
            doc_uid=doc_uid,
            pages=pages,
            source_path=str(json_path)
        )

    def _parse_page(self, page_idx: int, page_data: Dict) -> DocumentPage:
        """解析单个页面"""
        blocks = []
        tables = []

        for block_data in page_data.get("blocks", []):
            if "table" in block_data:
                table = self._parse_table(block_data)
                tables.append(table)
            else:
                block = self._parse_block(block_data)
                blocks.append(block)

        blocks.sort(key=lambda b: b.order)

        return DocumentPage(
            page_num=page_idx + 1,
            blocks=blocks,
            tables=tables,
            bbox=page_data.get("bbox", [])
        )

    def _parse_block(self, block_data: Dict) -> TextBlock:
        """解析文本块"""
        return TextBlock(
            text=block_data.get("text", ""),
            bbox=block_data.get("bbox", []),
            uuid=block_data.get("uuid", ""),
            order=block_data.get("order", 0)
        )

    def _parse_table(self, block_data: Dict) -> Table:
        """解析表格"""
        table_data = block_data.get("table", {})
        cells = []

        for cell_data in table_data.get("cells", []):
            cell = TableCell(
                text=cell_data.get("text", ""),
                row=cell_data.get("row", 0),
                col=cell_data.get("col", 0),
                row_span=cell_data.get("row_span", 1),
                col_span=cell_data.get("col_span", 1)
            )
            cells.append(cell)

        return Table(
            cells=cells,
            bbox=block_data.get("bbox", []),
            uuid=block_data.get("uuid", "")
        )

    def get_all_text(self, doc: ParsedDocument) -> str:
        """获取文档所有文本内容"""
        texts = []
        for page in doc.pages:
            for block in page.blocks:
                if block.text.strip():
                    texts.append(block.text.strip())
        return "\n".join(texts)
