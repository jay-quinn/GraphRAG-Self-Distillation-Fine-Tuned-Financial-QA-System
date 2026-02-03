"""中间结果缓存和断点恢复"""
import json
import logging
from pathlib import Path
from typing import Iterable, List, Optional, Set

from .generator import HardNegative, NegativeSampleResult


logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_PATH = Path("data/training/cache/hard_negatives_checkpoint.jsonl")


def _serialize_result(result: NegativeSampleResult) -> dict:
    """序列化结果为字典"""
    return {
        "query": result.query,
        "positive": result.positive,
        "hard_negatives": [
            {"text": item.text, "type": item.type}
            for item in result.hard_negatives
        ],
    }


def _deserialize_result(payload: dict) -> Optional[NegativeSampleResult]:
    """反序列化字典为结果对象"""
    query = payload.get("query")
    positive = payload.get("positive")
    if not isinstance(query, str) or not isinstance(positive, str):
        return None

    hard_negatives_payload = payload.get("hard_negatives", [])
    hard_negatives: List[HardNegative] = []
    if isinstance(hard_negatives_payload, list):
        for item in hard_negatives_payload:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            negative_type = item.get("type")
            if isinstance(text, str) and isinstance(negative_type, str):
                hard_negatives.append(HardNegative(text=text, type=negative_type))

    return NegativeSampleResult(
        query=query,
        positive=positive,
        hard_negatives=hard_negatives,
    )


class CheckpointManager:
    """管理 JSONL 格式的断点缓存"""

    def __init__(self, checkpoint_path: Optional[str] = None) -> None:
        self.checkpoint_path = (
            Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT_PATH
        )

    def save_checkpoint(self, results: List[NegativeSampleResult]) -> None:
        """追加保存结果到缓存文件"""
        if not results:
            return

        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with self.checkpoint_path.open("a", encoding="utf-8") as f:
            for result in results:
                payload = _serialize_result(result)
                f.write(json.dumps(payload, ensure_ascii=False))
                f.write("\n")

    def _iter_payloads(self) -> Iterable[dict]:
        """迭代读取缓存文件中的 JSON 对象"""
        if not self.checkpoint_path.exists():
            return iter(())
        with self.checkpoint_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    yield json.loads(stripped)
                except json.JSONDecodeError:
                    logger.warning(
                        "Invalid JSON line in checkpoint: %s:%d",
                        self.checkpoint_path,
                        line_number,
                    )

    def load_checkpoint(self) -> List[NegativeSampleResult]:
        """加载所有已缓存的结果"""
        if not self.checkpoint_path.exists():
            return []

        results: List[NegativeSampleResult] = []
        for payload in self._iter_payloads():
            if not isinstance(payload, dict):
                continue
            result = _deserialize_result(payload)
            if result is not None:
                results.append(result)
        return results

    def get_processed_queries(self) -> Set[str]:
        """获取已处理的 query 集合（仅包含成功反序列化的条目）"""
        if not self.checkpoint_path.exists():
            return set()

        queries: Set[str] = set()
        for payload in self._iter_payloads():
            if not isinstance(payload, dict):
                continue
            # 仅当完整反序列化成功时才计为已处理
            result = _deserialize_result(payload)
            if result is not None:
                queries.add(result.query)
        return queries

    def clear_checkpoint(self) -> None:
        """清除缓存文件"""
        try:
            self.checkpoint_path.unlink()
        except FileNotFoundError:
            pass
