"""批量 PDF 转 Markdown 处理脚本，支持断点续传和并发处理"""
import json
import os
import threading
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from .azure_doc_intel import AzureDocIntelClient
from .markdown_formatter import MarkdownFormatter
from .table_converter import TableToNaturalLanguageConverter


class RateLimiter:
    """简单的速率限制器"""
    def __init__(self, max_per_second: float = 5.0):
        self.min_interval = 1.0 / max_per_second
        self.last_time = 0.0
        self._lock = threading.Lock()

    def acquire(self):
        """获取执行许可，必要时等待"""
        with self._lock:
            now = time.time()
            wait_time = self.min_interval - (now - self.last_time)
            if wait_time > 0:
                time.sleep(wait_time)
            self.last_time = time.time()


@dataclass
class ProcessingStats:
    """处理统计（线程安全）"""
    total: int = 0
    success: int = 0
    failed: int = 0
    skipped: int = 0
    errors: List[Dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_success(self):
        with self._lock:
            self.success += 1

    def add_failed(self, file: str, error: str):
        with self._lock:
            self.failed += 1
            self.errors.append({"file": file, "error": error})

    def add_skipped(self):
        with self._lock:
            self.skipped += 1


class BatchProcessor:
    """批量处理器，支持断点续传和并发"""

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        checkpoint_file: Optional[str] = None,
        max_workers: int = 10,
        requests_per_second: float = 3.0,
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.checkpoint_file = Path(checkpoint_file) if checkpoint_file else \
            self.output_dir / ".checkpoint.json"
        self.max_workers = max_workers

        self.processed_files: set = set()
        self._checkpoint_lock = threading.Lock()
        self._processed_lock = threading.Lock()
        self._rate_limiter = RateLimiter(max_per_second=requests_per_second)

        self._load_checkpoint()

    def _create_client(self) -> AzureDocIntelClient:
        """为每个线程创建独立的 Azure 客户端"""
        return AzureDocIntelClient()

    def _create_formatter(self) -> MarkdownFormatter:
        """为每个线程创建独立的 formatter（含 converter）"""
        converter = TableToNaturalLanguageConverter()
        return MarkdownFormatter(converter=converter)

    def _load_checkpoint(self):
        """加载断点"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, "r") as f:
                data = json.load(f)
                self.processed_files = set(data.get("processed", []))

    def _save_checkpoint(self):
        """保存断点（线程安全）"""
        with self._checkpoint_lock:
            self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            with self._processed_lock:
                processed_list = list(self.processed_files)
            with open(self.checkpoint_file, "w") as f:
                json.dump({
                    "processed": processed_list,
                    "updated_at": datetime.now().isoformat()
                }, f, indent=2)

    def _mark_processed(self, doc_uid: str):
        """标记文件已处理（线程安全）"""
        with self._processed_lock:
            self.processed_files.add(doc_uid)

    def _is_processed(self, doc_uid: str) -> bool:
        """检查文件是否已处理（线程安全）"""
        with self._processed_lock:
            return doc_uid in self.processed_files

    def get_pdf_files(self) -> List[Path]:
        """获取所有待处理的 PDF 文件"""
        return sorted(self.input_dir.glob("*.pdf"))

    def process_single(
        self,
        pdf_path: Path,
        client: AzureDocIntelClient,
        formatter: MarkdownFormatter
    ) -> Tuple[bool, Optional[str]]:
        """处理单个 PDF 文件，返回 (成功, 错误信息)"""
        doc_uid = pdf_path.stem
        output_path = self.output_dir / f"{doc_uid}.md"

        result = client.convert_pdf_to_markdown(str(pdf_path))

        if not result.success:
            return False, result.error or "Conversion failed"

        formatter.save_markdown(
            content=result.markdown,
            output_path=str(output_path),
            source_file=pdf_path.name,
            page_count=result.page_count,
            doc_uid=doc_uid,
            conversion_time=result.conversion_time
        )

        return True, None

    def _worker(
        self,
        pdf_path: Path,
        stats: ProcessingStats,
        resume: bool
    ) -> None:
        """单个工作线程处理函数"""
        doc_uid = pdf_path.stem

        if resume and self._is_processed(doc_uid):
            stats.add_skipped()
            return

        # 速率限制 - 在发起 API 请求前等待
        self._rate_limiter.acquire()

        # 每个线程使用独立的客户端和格式化器
        client = self._create_client()
        formatter = self._create_formatter()

        try:
            success, error = self.process_single(pdf_path, client, formatter)
            if success:
                stats.add_success()
                self._mark_processed(doc_uid)
            else:
                stats.add_failed(pdf_path.name, error or "Unknown error")
        except Exception as e:
            stats.add_failed(pdf_path.name, str(e))

    def process_all(self, resume: bool = True) -> ProcessingStats:
        """批量并发处理所有 PDF 文件"""
        pdf_files = self.get_pdf_files()
        stats = ProcessingStats(total=len(pdf_files))

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 过滤已处理的文件
        if resume:
            pending_files = [f for f in pdf_files if not self._is_processed(f.stem)]
            stats.skipped = len(pdf_files) - len(pending_files)
        else:
            pending_files = pdf_files

        if not pending_files:
            print("所有文件已处理完成，无需重新处理")
            return stats

        print(f"待处理文件: {len(pending_files)}, 并发数: {self.max_workers}")

        checkpoint_interval = 20
        completed_count = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._worker, pdf_path, stats, resume): pdf_path
                for pdf_path in pending_files
            }

            with tqdm(total=len(pending_files), desc="Converting PDFs") as pbar:
                for future in as_completed(futures):
                    pdf_path = futures[future]
                    try:
                        future.result()
                    except Exception as e:
                        stats.add_failed(pdf_path.name, f"Worker exception: {e}")

                    completed_count += 1
                    pbar.update(1)

                    # 定期保存 checkpoint
                    if completed_count % checkpoint_interval == 0:
                        self._save_checkpoint()

        self._save_checkpoint()
        return stats


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="批量转换 PDF 到 Markdown")
    parser.add_argument(
        "--input-dir",
        default="/home/nosudo/qianyj/finan/data/doc/dev",
        help="输入目录"
    )
    parser.add_argument(
        "--output-dir",
        default="/home/nosudo/qianyj/finan/data/markdown",
        help="输出目录"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="不使用断点续传"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="并发工作线程数（默认 10）"
    )
    parser.add_argument(
        "--rps",
        type=float,
        default=3.0,
        help="每秒最大请求数（默认 3.0）"
    )

    args = parser.parse_args()

    processor = BatchProcessor(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_workers=args.workers,
        requests_per_second=args.rps
    )

    stats = processor.process_all(resume=not args.no_resume)

    print(f"\n处理完成:")
    print(f"  总数: {stats.total}")
    print(f"  成功: {stats.success}")
    print(f"  失败: {stats.failed}")
    print(f"  跳过: {stats.skipped}")

    if stats.errors:
        print(f"\n错误列表 ({len(stats.errors)}):")
        for err in stats.errors[:10]:
            print(f"  - {err['file']}: {err['error']}")


if __name__ == "__main__":
    main()
