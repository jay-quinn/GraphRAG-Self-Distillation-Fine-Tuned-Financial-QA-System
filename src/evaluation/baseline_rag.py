"""普通 RAG 基线实现。

使用 FAISS 向量索引 + BGE-M3 嵌入模型实现基础检索功能。
"""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from FlagEmbedding import BGEM3FlagModel


class BaselineRAG:
    """基于 FAISS + BGE-M3 的普通 RAG 系统。"""

    def __init__(self, model_path: str, use_gpu: bool = True, batch_size: int = 32):
        self.model_path = model_path
        self._batch_size = batch_size
        self._model = BGEM3FlagModel(model_path, use_fp16=use_gpu)

        self._index: faiss.IndexFlatIP | None = None
        self._doc_ids: list[str] = []
        self._documents: list[str] = []

        # GPU 资源
        self._use_gpu = use_gpu and hasattr(faiss, "StandardGpuResources")
        self._gpu_res = None
        if self._use_gpu:
            try:
                self._gpu_res = faiss.StandardGpuResources()
            except Exception:
                self._use_gpu = False

    def build_index(self, documents: list[str], doc_ids: list[str] | None = None):
        """构建文档索引。"""
        if not documents:
            raise ValueError("documents 不能为空")

        self._documents = list(documents)
        self._doc_ids = doc_ids if doc_ids else [str(i) for i in range(len(documents))]

        if len(self._doc_ids) != len(self._documents):
            raise ValueError("doc_ids 长度必须与 documents 一致")

        # 分批编码
        all_embeddings = []
        for i in range(0, len(self._documents), self._batch_size):
            batch = self._documents[i : i + self._batch_size]
            embeddings = self._encode(batch)
            all_embeddings.append(embeddings)

        all_embeddings = np.vstack(all_embeddings)

        # 创建索引
        dim = all_embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        if self._use_gpu and self._gpu_res:
            try:
                self._index = faiss.index_cpu_to_gpu(self._gpu_res, 0, self._index)
            except Exception:
                self._use_gpu = False  # 降级到 CPU
        self._index.add(all_embeddings)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """检索 Top-K 相关文档。

        Returns:
            [{"doc_id": str, "text": str, "score": float}, ...]
        """
        if self._index is None:
            raise ValueError("索引未构建或加载")

        k = min(top_k, len(self._documents))
        if k <= 0:
            return []

        query_vec = self._encode([query])
        scores, indices = self._index.search(query_vec, k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results.append({
                "doc_id": self._doc_ids[idx],
                "text": self._documents[idx],
                "score": float(score),
            })
        return results

    def save_index(self, path: str):
        """保存索引到文件。"""
        if self._index is None:
            raise ValueError("索引未构建")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # GPU 索引需转回 CPU
        index_to_save = self._index
        if self._use_gpu and hasattr(faiss, "index_gpu_to_cpu"):
            index_to_save = faiss.index_gpu_to_cpu(self._index)

        faiss.write_index(index_to_save, str(path))

        # 保存元数据
        meta = {"doc_ids": self._doc_ids, "documents": self._documents}
        with open(f"{path}.meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

    def load_index(self, path: str):
        """从文件加载索引。"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"索引文件不存在: {path}")

        meta_path = Path(f"{path}.meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"元数据文件不存在: {meta_path}")

        self._index = faiss.read_index(str(path))
        if self._use_gpu and self._gpu_res:
            try:
                self._index = faiss.index_cpu_to_gpu(self._gpu_res, 0, self._index)
            except Exception:
                self._use_gpu = False  # 降级到 CPU

        # 加载并校验元数据
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        self._doc_ids = meta["doc_ids"]
        self._documents = meta["documents"]

        # 校验一致性
        if len(self._doc_ids) != len(self._documents):
            raise ValueError("元数据中 doc_ids 与 documents 长度不一致")
        if len(self._documents) != self._index.ntotal:
            raise ValueError(f"文档数量 ({len(self._documents)}) 与索引大小 ({self._index.ntotal}) 不一致")

    def _encode(self, texts: list[str]) -> np.ndarray:
        """编码文本为归一化向量。"""
        result = self._model.encode(
            texts,
            batch_size=self._batch_size,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        embeddings = result["dense_vecs"]
        if hasattr(embeddings, "cpu"):
            embeddings = embeddings.cpu().numpy()
        embeddings = np.atleast_2d(embeddings).astype(np.float32)

        # L2 归一化（配合 IndexFlatIP 实现余弦相似度）
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.maximum(norms, 1e-12)
