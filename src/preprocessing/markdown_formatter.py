"""Markdown 输出格式化模块"""
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional
import yaml

from .html_table_parser import detect_html_tables, extract_table_context
from .table_converter import TableToNaturalLanguageConverter

logger = logging.getLogger(__name__)

_TABLE_CONVERTED_START = "<!-- TABLE_CONVERTED:START -->"
_TABLE_CONVERTED_END = "<!-- TABLE_CONVERTED:END -->"


class MarkdownFormatter:
    """Markdown 格式化器，包含 YAML front matter"""

    def __init__(self, converter: Optional[TableToNaturalLanguageConverter] = None):
        self._converter = converter

    def postprocess_content(self, content: str) -> str:
        """后处理内容：将 HTML 表格转换为自然语言描述"""
        if not content or not self._converter:
            return content

        tables = detect_html_tables(content)
        if not tables:
            return content

        # 只处理顶层表格（过滤掉嵌套在其他表格内的表格）
        top_level_tables = []
        for i, (start, end, html) in enumerate(tables):
            is_nested = False
            for j, (other_start, other_end, _) in enumerate(tables):
                if i != j and other_start < start and end < other_end:
                    is_nested = True
                    break
            if not is_nested:
                if _TABLE_CONVERTED_START not in content[max(0, start - 50):start]:
                    top_level_tables.append((start, end, html))

        if not top_level_tables:
            return content

        result = content
        offset = 0

        for start, end, table_html in top_level_tables:
            context = extract_table_context(content, start, end)
            converted = self._converter.convert(
                table_html,
                context_before=context["before"],
                context_after=context["after"],
            )

            if converted != table_html:
                wrapped = f"{_TABLE_CONVERTED_START}\n{converted}\n{_TABLE_CONVERTED_END}"
                adj_start = start + offset
                adj_end = end + offset
                result = result[:adj_start] + wrapped + result[adj_end:]
                offset += len(wrapped) - (end - start)
            else:
                logger.warning(f"表格转换失败，保留原始 HTML (位置 {start}-{end})")

        return result

    def format_with_frontmatter(
        self,
        content: str,
        source_file: str,
        page_count: int,
        doc_uid: str,
        conversion_time: float = 0.0,
        extra_metadata: Optional[dict] = None,
        postprocess: bool = True,
    ) -> str:
        """格式化 Markdown 内容，添加 YAML front matter"""
        if postprocess:
            content = self.postprocess_content(content)

        metadata = {
            "source_file": source_file,
            "doc_uid": doc_uid,
            "page_count": page_count,
            "conversion_time": round(conversion_time, 2),
            "converted_at": datetime.now().isoformat()
        }

        if extra_metadata:
            metadata.update(extra_metadata)

        frontmatter = yaml.dump(metadata, allow_unicode=True, default_flow_style=False)
        return f"---\n{frontmatter}---\n\n{content}"

    def save_markdown(
        self,
        content: str,
        output_path: str,
        source_file: str,
        page_count: int,
        doc_uid: str,
        conversion_time: float = 0.0
    ) -> str:
        """保存格式化后的 Markdown 文件"""
        formatted = self.format_with_frontmatter(
            content=content,
            source_file=source_file,
            page_count=page_count,
            doc_uid=doc_uid,
            conversion_time=conversion_time
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(formatted)

        return str(output_path)


def reprocess_markdown_file(
    file_path: str,
    converter: TableToNaturalLanguageConverter,
) -> tuple[bool, str]:
    """重处理单个 Markdown 文件，返回 (成功, 消息)"""
    path = Path(file_path)
    if not path.exists():
        return False, f"文件不存在: {file_path}"

    content = path.read_text(encoding="utf-8")

    frontmatter_match = re.match(r"^---\n(.*?)\n---\n\n?", content, re.DOTALL)
    if frontmatter_match:
        frontmatter = frontmatter_match.group(0)
        body = content[len(frontmatter):]
    else:
        frontmatter = ""
        body = content

    tables = detect_html_tables(body)
    unconverted = [t for t in tables if _TABLE_CONVERTED_START not in body[max(0, t[0] - 50):t[0]]]

    if not unconverted:
        return True, "无需处理（无未转换的表格）"

    formatter = MarkdownFormatter(converter)
    processed_body = formatter.postprocess_content(body)

    path.write_text(frontmatter + processed_body, encoding="utf-8")
    return True, f"已转换 {len(unconverted)} 个表格"


async def reprocess_markdown_directory(
    directory: str,
    converter: TableToNaturalLanguageConverter,
    max_concurrent: int = 5,
    rate_limit_per_second: float = 5.0,
) -> dict[str, int]:
    """批量重处理目录下的 Markdown 文件"""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    if rate_limit_per_second <= 0:
        rate_limit_per_second = 5.0

    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise ValueError(f"目录不存在: {directory}")

    md_files = list(dir_path.glob("**/*.md"))
    stats = {"success": 0, "failed": 0, "skipped": 0}

    semaphore = asyncio.Semaphore(max_concurrent)
    interval = 1.0 / rate_limit_per_second
    last_call_time = [0.0]
    lock = asyncio.Lock()

    async def process_file(file_path: Path) -> None:
        async with semaphore:
            async with lock:
                now = asyncio.get_event_loop().time()
                wait_time = interval - (now - last_call_time[0])
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
                last_call_time[0] = asyncio.get_event_loop().time()

            loop = asyncio.get_event_loop()
            with ThreadPoolExecutor(max_workers=1) as executor:
                try:
                    success, msg = await loop.run_in_executor(
                        executor, reprocess_markdown_file, str(file_path), converter
                    )
                    if success:
                        if "无需处理" in msg:
                            stats["skipped"] += 1
                        else:
                            stats["success"] += 1
                        logger.info(f"{file_path.name}: {msg}")
                    else:
                        stats["failed"] += 1
                        logger.error(f"{file_path.name}: {msg}")
                except Exception as e:
                    stats["failed"] += 1
                    logger.error(f"{file_path.name}: 处理失败 - {e}")

    await asyncio.gather(*[process_file(f) for f in md_files])
    return stats


def main():
    """命令行入口"""
    import argparse
    import asyncio
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser(description="Markdown 格式化工具")
    parser.add_argument("--reprocess", type=str, help="重处理指定目录或文件")
    parser.add_argument("--max-concurrent", type=int, default=5, help="最大并发数")
    args = parser.parse_args()

    if args.reprocess:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        converter = TableToNaturalLanguageConverter()
        path = Path(args.reprocess)

        if path.is_file():
            success, msg = reprocess_markdown_file(str(path), converter)
            print(f"{'成功' if success else '失败'}: {msg}")
        elif path.is_dir():
            stats = asyncio.run(reprocess_markdown_directory(
                str(path), converter, max_concurrent=args.max_concurrent
            ))
            print(f"处理完成: 成功 {stats['success']}, 失败 {stats['failed']}, 跳过 {stats['skipped']}")
        else:
            print(f"路径不存在: {args.reprocess}")


if __name__ == "__main__":
    main()
