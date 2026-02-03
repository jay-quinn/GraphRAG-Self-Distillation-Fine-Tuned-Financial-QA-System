"""Reprocess markdown files to regenerate table descriptions in English.

This script:
1. Clears the checkpoint file to force reprocessing
2. Re-converts PDFs using Azure Document Intelligence
3. Uses the updated English prompt for table conversion

Usage:
    python -m src.preprocessing.reprocess_tables --input-dir data/doc/dev --output-dir data/markdown
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Set

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def get_files_with_chinese_tables(markdown_dir: Path) -> Set[str]:
    """Find markdown files containing Chinese table descriptions."""
    chinese_pattern_keywords = [
        "截至", "年度", "期初", "期末", "余额", "增加", "减少",
        "千美元", "百万美元", "净利润", "营业收入", "总计"
    ]

    files_to_reprocess = set()

    for md_file in markdown_dir.glob("*.md"):
        content = md_file.read_text(encoding="utf-8")

        # Check if file has TABLE_CONVERTED markers
        if "TABLE_CONVERTED:START" not in content:
            continue

        # Check for Chinese characters in TABLE_CONVERTED sections
        import re
        pattern = r"<!-- TABLE_CONVERTED:START -->(.*?)<!-- TABLE_CONVERTED:END -->"
        matches = re.findall(pattern, content, re.DOTALL)

        for match in matches:
            # Check if content contains Chinese characters
            if any(keyword in match for keyword in chinese_pattern_keywords):
                files_to_reprocess.add(md_file.stem)
                break
            # Also check for common Chinese character ranges
            if re.search(r'[\u4e00-\u9fff]', match):
                files_to_reprocess.add(md_file.stem)
                break

    return files_to_reprocess


def clear_checkpoint(checkpoint_file: Path, files_to_reprocess: Set[str]):
    """Remove specified files from checkpoint so they will be reprocessed."""
    if not checkpoint_file.exists():
        logger.info("No checkpoint file found")
        return

    with open(checkpoint_file, "r") as f:
        data = json.load(f)

    original_count = len(data.get("processed", []))
    data["processed"] = [
        f for f in data.get("processed", [])
        if f not in files_to_reprocess
    ]
    removed_count = original_count - len(data["processed"])

    with open(checkpoint_file, "w") as f:
        json.dump(data, f, indent=2)

    logger.info(f"Removed {removed_count} files from checkpoint")


def main():
    parser = argparse.ArgumentParser(description="Reprocess markdown files with English table descriptions")
    parser.add_argument(
        "--input-dir",
        default="/home/nosudo/qianyj/finan/data/doc/dev",
        help="Input directory containing PDF files"
    )
    parser.add_argument(
        "--output-dir",
        default="/home/nosudo/qianyj/finan/data/markdown",
        help="Output directory for markdown files"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show what would be done without making changes"
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually run the batch processor after clearing checkpoint"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="Number of concurrent workers (default: 10)"
    )
    parser.add_argument(
        "--rps",
        type=float,
        default=3.0,
        help="Max requests per second (default: 3.0)"
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    checkpoint_file = output_dir / ".checkpoint.json"

    if not output_dir.exists():
        logger.error(f"Output directory does not exist: {output_dir}")
        sys.exit(1)

    # Find files with Chinese table descriptions
    logger.info("Scanning for files with Chinese table descriptions...")
    files_to_reprocess = get_files_with_chinese_tables(output_dir)

    logger.info(f"Found {len(files_to_reprocess)} files with Chinese table descriptions")

    if args.dry_run:
        logger.info("Dry run mode - showing first 20 files:")
        for f in sorted(files_to_reprocess)[:20]:
            print(f"  - {f}")
        if len(files_to_reprocess) > 20:
            print(f"  ... and {len(files_to_reprocess) - 20} more")
        return

    # Clear checkpoint for files that need reprocessing
    clear_checkpoint(checkpoint_file, files_to_reprocess)

    if args.run:
        logger.info(f"Starting batch reprocessing with {args.workers} workers, {args.rps} RPS...")
        from .batch_processor import BatchProcessor

        processor = BatchProcessor(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            max_workers=args.workers,
            requests_per_second=args.rps
        )

        stats = processor.process_all(resume=True)

        print(f"\nProcessing complete:")
        print(f"  Total: {stats.total}")
        print(f"  Success: {stats.success}")
        print(f"  Failed: {stats.failed}")
        print(f"  Skipped: {stats.skipped}")

        if stats.errors:
            print(f"\nErrors ({len(stats.errors)}):")
            for err in stats.errors[:10]:
                print(f"  - {err['file']}: {err['error']}")
    else:
        logger.info("Checkpoint cleared. Run with --run to start reprocessing.")
        logger.info("Or run: python -m src.preprocessing.batch_processor")


if __name__ == "__main__":
    main()
