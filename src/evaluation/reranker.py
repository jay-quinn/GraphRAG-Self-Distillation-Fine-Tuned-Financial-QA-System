"""Reranker 模块 - 使用 BGE-Reranker 对检索结果重排序。"""
from __future__ import annotations

DEFAULT_MODEL = "BAAI/bge-reranker-base"


class Reranker:
    """BGE Reranker 封装，支持 GPU/CPU 自动选择。"""

    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 32, use_gpu: bool = True):
        self.model_name = model_name
        self._batch_size = batch_size
        self._device, self._use_fp16 = self._detect_device(use_gpu)
        self._model = self._load_model()

    @staticmethod
    def _detect_device(use_gpu: bool) -> tuple[str, bool]:
        """检测可用设备，优先使用 GPU。"""
        if not use_gpu:
            return "cpu", False
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda", True
        except ImportError:
            pass
        return "cpu", False

    def _load_model(self):
        """加载 FlagReranker 模型。"""
        from FlagEmbedding import FlagReranker
        try:
            return FlagReranker(
                self.model_name,
                use_fp16=self._use_fp16,
                device=self._device,
            )
        except TypeError:
            return FlagReranker(self.model_name, use_fp16=self._use_fp16)

    def rerank(
        self, query: str, passages: list[str], top_k: int
    ) -> list[dict[str, float | int | str]]:
        """对段落重排序。

        Args:
            query: 查询文本
            passages: 候选段落列表
            top_k: 返回 Top-K 结果

        Returns:
            [{"text": str, "score": float, "index": int}, ...]
            按 score 降序排列
        """
        if not passages or top_k <= 0:
            return []

        pairs = [[query, p] for p in passages]
        scores = self._model.compute_score(pairs, batch_size=self._batch_size)

        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        if isinstance(scores, (float, int)):
            scores = [scores]

        # 确保 scores 与 passages 长度一致
        if len(scores) != len(passages):
            raise ValueError(f"Reranker scores count ({len(scores)}) != passages count ({len(passages)})")

        results = [
            {"text": p, "score": float(s), "index": i}
            for i, (p, s) in enumerate(zip(passages, scores))
        ]
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
