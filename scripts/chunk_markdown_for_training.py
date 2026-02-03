#!/usr/bin/env python3
"""使用 BGE-M3 tokenizer 切分 Markdown 文件用于训练

特点：
1. 使用 BGE-M3 的 tokenizer 精确计算 token 数
2. 智能处理段落边界，避免截断句子
3. 特殊处理转换后的表格（保持完整性）
4. 支持 overlap 以保持上下文连续性
"""
import re
from pathlib import Path
from typing import List, Tuple
from dataclasses import dataclass

from transformers import AutoTokenizer
from tqdm import tqdm


@dataclass
class Chunk:
    """文本块"""
    text: str
    token_count: int
    source_file: str
    chunk_id: int
    is_table: bool = False  # 是否包含转换后的表格


class MarkdownChunker:
    """Markdown 文本切分器"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        chunk_size: int = 300,
        overlap: int = 50,
        max_chunk_size: int = 512,
    ):
        """
        Args:
            model_name: 模型名称
            chunk_size: 目标 chunk 大小（tokens）
            overlap: 重叠大小（tokens）
            max_chunk_size: 最大 chunk 大小（tokens），超过会强制切分
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_chunk_size = max_chunk_size

        # 正则表达式
        self.frontmatter_re = re.compile(r'^---\n.*?\n---\n\n?', re.DOTALL)
        self.table_start_re = re.compile(r'<!-- TABLE_CONVERTED:START -->')
        self.table_end_re = re.compile(r'<!-- TABLE_CONVERTED:END -->')
        self.page_marker_re = re.compile(r'<!-- Page(Footer|Number)=.*?-->')

    def count_tokens(self, text: str) -> int:
        """计算文本的 token 数"""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def strip_frontmatter(self, text: str) -> str:
        """移除 YAML frontmatter"""
        return self.frontmatter_re.sub('', text, count=1)

    def extract_table_blocks(self, text: str) -> List[Tuple[int, int, str]]:
        """提取转换后的表格块

        Returns:
            List of (start_pos, end_pos, table_text)
        """
        tables = []
        for match in self.table_start_re.finditer(text):
            start = match.start()
            end_match = self.table_end_re.search(text, start)
            if end_match:
                end = end_match.end()
                table_text = text[start:end]
                tables.append((start, end, table_text))
        return tables

    def split_into_paragraphs(self, text: str) -> List[str]:
        """将文本分割为段落

        策略：
        1. 按双换行符分割
        2. 移除页面标记
        3. 保留非空段落
        """
        # 移除页面标记
        text = self.page_marker_re.sub('', text)

        # 按双换行符分割
        paragraphs = text.split('\n\n')

        # 清理并过滤
        cleaned = []
        for para in paragraphs:
            para = para.strip()
            if para and len(para) > 10:  # 过滤太短的段落
                cleaned.append(para)

        return cleaned

    def merge_paragraphs_to_chunks(
        self,
        paragraphs: List[str],
        table_blocks: List[Tuple[int, int, str]]
    ) -> List[Chunk]:
        """将段落合并为 chunks

        策略：
        1. 优先保持段落完整性
        2. 表格块尽量保持完整（如果不超过 max_chunk_size）
        3. 使用 overlap 保持上下文连续性
        """
        chunks = []
        current_chunk = []
        current_tokens = 0
        chunk_id = 0

        for para in paragraphs:
            para_tokens = self.count_tokens(para)

            # 检查是否是表格块
            is_table = any(
                table_text in para
                for _, _, table_text in table_blocks
            )

            # 如果单个段落超过 max_chunk_size，需要强制切分
            if para_tokens > self.max_chunk_size:
                # 先保存当前 chunk
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunks.append(Chunk(
                        text=chunk_text,
                        token_count=self.count_tokens(chunk_text),
                        source_file="",
                        chunk_id=chunk_id,
                        is_table=False
                    ))
                    chunk_id += 1
                    current_chunk = []
                    current_tokens = 0

                # 强制切分长段落
                sub_chunks = self._split_long_paragraph(para, is_table)
                for sub_chunk in sub_chunks:
                    chunks.append(Chunk(
                        text=sub_chunk,
                        token_count=self.count_tokens(sub_chunk),
                        source_file="",
                        chunk_id=chunk_id,
                        is_table=is_table
                    ))
                    chunk_id += 1
                continue

            # 如果添加这个段落会超过 chunk_size
            if current_tokens + para_tokens > self.chunk_size:
                # 保存当前 chunk
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunks.append(Chunk(
                        text=chunk_text,
                        token_count=self.count_tokens(chunk_text),
                        source_file="",
                        chunk_id=chunk_id,
                        is_table=False
                    ))
                    chunk_id += 1

                # 开始新 chunk，考虑 overlap
                if self.overlap > 0 and current_chunk:
                    # 保留最后几个段落作为 overlap
                    overlap_paras = []
                    overlap_tokens = 0
                    for p in reversed(current_chunk):
                        p_tokens = self.count_tokens(p)
                        if overlap_tokens + p_tokens <= self.overlap:
                            overlap_paras.insert(0, p)
                            overlap_tokens += p_tokens
                        else:
                            break
                    current_chunk = overlap_paras
                    current_tokens = overlap_tokens
                else:
                    current_chunk = []
                    current_tokens = 0

            # 添加段落到当前 chunk
            current_chunk.append(para)
            current_tokens += para_tokens

        # 保存最后一个 chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append(Chunk(
                text=chunk_text,
                token_count=self.count_tokens(chunk_text),
                source_file="",
                chunk_id=chunk_id,
                is_table=False
            ))

        return chunks

    def _split_long_paragraph(self, para: str, is_table: bool) -> List[str]:
        """强制切分超长段落

        策略：
        1. 如果是表格，按句子切分
        2. 如果是普通文本，按句子切分
        3. 如果句子还是太长，按固定 token 数切分
        """
        # 按句子分割（简单版本）
        sentences = re.split(r'(?<=[.!?])\s+', para)

        sub_chunks = []
        current = []
        current_tokens = 0

        for sent in sentences:
            sent_tokens = self.count_tokens(sent)

            # 如果单个句子超过 max_chunk_size，需要硬切分
            if sent_tokens > self.max_chunk_size:
                if current:
                    sub_chunks.append(' '.join(current))
                    current = []
                    current_tokens = 0

                # 硬切分句子
                words = sent.split()
                temp = []
                temp_tokens = 0
                for word in words:
                    word_tokens = self.count_tokens(word)
                    if temp_tokens + word_tokens > self.max_chunk_size:
                        if temp:
                            sub_chunks.append(' '.join(temp))
                        temp = [word]
                        temp_tokens = word_tokens
                    else:
                        temp.append(word)
                        temp_tokens += word_tokens
                if temp:
                    sub_chunks.append(' '.join(temp))
                continue

            if current_tokens + sent_tokens > self.chunk_size:
                if current:
                    sub_chunks.append(' '.join(current))
                current = [sent]
                current_tokens = sent_tokens
            else:
                current.append(sent)
                current_tokens += sent_tokens

        if current:
            sub_chunks.append(' '.join(current))

        return sub_chunks

    def chunk_file(self, file_path: Path) -> List[Chunk]:
        """切分单个 Markdown 文件"""
        text = file_path.read_text(encoding='utf-8')

        # 移除 frontmatter
        text = self.strip_frontmatter(text)

        # 提取表格块
        table_blocks = self.extract_table_blocks(text)

        # 分割为段落
        paragraphs = self.split_into_paragraphs(text)

        # 合并为 chunks
        chunks = self.merge_paragraphs_to_chunks(paragraphs, table_blocks)

        # 设置 source_file
        for chunk in chunks:
            chunk.source_file = file_path.stem

        return chunks


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="切分 Markdown 文件用于训练")
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/markdown",
        help="输入目录（Markdown 文件）"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/chunks",
        help="输出目录"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=300,
        help="目标 chunk 大小（tokens）"
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
        help="重叠大小（tokens）"
    )
    parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=512,
        help="最大 chunk 大小（tokens）"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="BAAI/bge-m3",
        help="模型名称"
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 初始化 chunker
    print(f"初始化 chunker (chunk_size={args.chunk_size}, overlap={args.overlap})...")
    chunker = MarkdownChunker(
        model_name=args.model_name,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        max_chunk_size=args.max_chunk_size
    )

    # 处理所有 Markdown 文件
    md_files = list(input_dir.glob("*.md"))
    print(f"找到 {len(md_files)} 个 Markdown 文件")

    all_chunks = []
    stats = {
        'total_files': 0,
        'total_chunks': 0,
        'total_tokens': 0,
        'table_chunks': 0,
        'token_counts': []
    }

    for md_file in tqdm(md_files, desc="处理文件"):
        try:
            chunks = chunker.chunk_file(md_file)
            all_chunks.extend(chunks)

            stats['total_files'] += 1
            stats['total_chunks'] += len(chunks)
            stats['table_chunks'] += sum(1 for c in chunks if c.is_table)

            for chunk in chunks:
                stats['total_tokens'] += chunk.token_count
                stats['token_counts'].append(chunk.token_count)

        except Exception as e:
            print(f"\n错误: 处理 {md_file.name} 失败: {e}")
            continue

    # 保存 chunks
    print(f"\n保存 {len(all_chunks)} 个 chunks...")

    # 方式 1: 保存为单独的文本文件
    for chunk in all_chunks:
        output_file = output_dir / f"{chunk.source_file}_chunk_{chunk.chunk_id:03d}.txt"
        output_file.write_text(chunk.text, encoding='utf-8')

    # 方式 2: 保存为 JSONL（包含元数据）
    import json
    jsonl_file = output_dir / "chunks.jsonl"
    with jsonl_file.open('w', encoding='utf-8') as f:
        for chunk in all_chunks:
            record = {
                'text': chunk.text,
                'token_count': chunk.token_count,
                'source_file': chunk.source_file,
                'chunk_id': chunk.chunk_id,
                'is_table': chunk.is_table
            }
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    # 打印统计信息
    print("\n=== 切分统计 ===")
    print(f"处理文件数: {stats['total_files']}")
    print(f"生成 chunks: {stats['total_chunks']}")
    print(f"包含表格的 chunks: {stats['table_chunks']}")
    print(f"总 tokens: {stats['total_tokens']}")
    print(f"平均 tokens/chunk: {stats['total_tokens'] / stats['total_chunks']:.1f}")

    if stats['token_counts']:
        import statistics
        print(f"Token 分布:")
        print(f"  最小: {min(stats['token_counts'])}")
        print(f"  最大: {max(stats['token_counts'])}")
        print(f"  中位数: {statistics.median(stats['token_counts']):.1f}")
        print(f"  95分位数: {sorted(stats['token_counts'])[int(len(stats['token_counts'])*0.95)]}")

    print(f"\n✓ 完成！输出目录: {output_dir}")
    print(f"  - 文本文件: {output_dir}/*.txt")
    print(f"  - JSONL 文件: {jsonl_file}")


if __name__ == "__main__":
    main()
