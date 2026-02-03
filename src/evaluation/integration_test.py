#!/usr/bin/env python3
"""端到端集成测试。

验证整个 RAG 系统的工作流程，包括：
1. 数据加载与解析
2. 嵌入模型加载
3. 索引构建与保存/加载
4. 检索功能
5. LLM 问答（可选）
6. 评估指标计算

运行方式:
    python src/evaluation/integration_test.py --quick  # 快速测试（5个样本）
    python src/evaluation/integration_test.py --full   # 完整测试（所有样本）
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.baseline_rag import BaselineRAG
from evaluation.metrics import normalize_answer, token_f1


class IntegrationTest:
    """集成测试类。"""

    def __init__(self, model_path: str, test_data_path: str, num_samples: int = 5):
        self.model_path = model_path
        self.test_data_path = test_data_path
        self.num_samples = num_samples
        self.results = []
        self.errors = []

    def run_all_tests(self) -> bool:
        """运行所有测试。"""
        print("=" * 80)
        print("RAG 系统端到端集成测试")
        print("=" * 80)

        tests = [
            ("1. 数据加载测试", self.test_data_loading),
            ("2. 嵌入模型测试", self.test_embedding_model),
            ("3. 索引构建测试", self.test_index_building),
            ("4. 索引保存/加载测试", self.test_index_persistence),
            ("5. 检索功能测试", self.test_retrieval),
            ("6. 评估指标测试", self.test_metrics),
        ]

        all_passed = True
        for name, test_func in tests:
            print(f"\n{name}")
            print("-" * 80)
            try:
                start_time = time.time()
                test_func()
                elapsed = time.time() - start_time
                print(f"✓ 通过 ({elapsed:.2f}s)")
                self.results.append({"test": name, "status": "PASS", "time": elapsed})
            except Exception as e:
                print(f"✗ 失败: {e}")
                self.errors.append({"test": name, "error": str(e)})
                self.results.append({"test": name, "status": "FAIL", "time": 0})
                all_passed = False

        self._print_summary()
        return all_passed

    def test_data_loading(self):
        """测试数据加载。"""
        if not Path(self.test_data_path).exists():
            raise FileNotFoundError(f"测试数据文件不存在: {self.test_data_path}")

        samples = self._load_test_samples()
        print(f"  - 成功加载 {len(samples)} 个样本")

        if not samples:
            raise ValueError("测试样本为空")

        # 验证样本格式
        sample = samples[0]
        required_fields = ["query", "pos", "neg"]
        for field in required_fields:
            if field not in sample:
                raise ValueError(f"样本缺少必需字段: {field}")

        print(f"  - 样本格式验证通过")
        print(f"  - 示例 query: {sample['query'][:100]}...")

    def test_embedding_model(self):
        """测试嵌入模型加载。"""
        from FlagEmbedding import BGEM3FlagModel

        model = BGEM3FlagModel(self.model_path, use_fp16=False)
        print(f"  - 成功加载模型: {self.model_path}")

        # 测试编码
        test_texts = ["Test sentence 1", "Test sentence 2"]
        result = model.encode(
            test_texts,
            batch_size=2,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )

        embeddings = result["dense_vecs"]
        if hasattr(embeddings, "cpu"):
            embeddings = embeddings.cpu().numpy()
        embeddings = np.atleast_2d(embeddings)

        print(f"  - 编码测试通过")
        print(f"  - 嵌入维度: {embeddings.shape[1]}")
        print(f"  - 嵌入数量: {embeddings.shape[0]}")

    def test_index_building(self):
        """测试索引构建。"""
        samples = self._load_test_samples()

        # 提取文档
        documents = []
        for sample in samples:
            documents.extend(sample.get("pos", []))

        if not documents:
            raise ValueError("没有可索引的文档")

        # 构建索引
        rag = BaselineRAG(self.model_path, use_gpu=False, batch_size=16)
        rag.build_index(documents)

        print(f"  - 成功构建索引，包含 {len(documents)} 个文档")
        print(f"  - 索引类型: FAISS IndexFlatIP")

    def test_index_persistence(self):
        """测试索引保存和加载。"""
        samples = self._load_test_samples()

        # 提取文档
        documents = []
        for sample in samples:
            documents.extend(sample.get("pos", []))

        # 构建索引
        rag1 = BaselineRAG(self.model_path, use_gpu=False, batch_size=16)
        rag1.build_index(documents)

        # 保存索引
        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "test_index.faiss"
            rag1.save_index(str(index_path))
            print(f"  - 索引已保存到临时目录")

            # 验证文件存在
            if not index_path.exists():
                raise FileNotFoundError("索引文件保存失败")
            if not Path(f"{index_path}.meta.json").exists():
                raise FileNotFoundError("元数据文件保存失败")

            # 加载索引
            rag2 = BaselineRAG(self.model_path, use_gpu=False)
            rag2.load_index(str(index_path))
            print(f"  - 索引加载成功")

            # 验证一致性
            test_query = samples[0]["query"]
            results1 = rag1.search(test_query, top_k=3)
            results2 = rag2.search(test_query, top_k=3)

            if len(results1) != len(results2):
                raise ValueError("加载前后检索结果数量不一致")

            for r1, r2 in zip(results1, results2):
                if r1["doc_id"] != r2["doc_id"]:
                    raise ValueError("加载前后检索结果顺序不一致")
                if abs(r1["score"] - r2["score"]) > 1e-5:
                    raise ValueError("加载前后检索分数不一致")

            print(f"  - 索引一致性验证通过")

    def test_retrieval(self):
        """测试检索功能。"""
        samples = self._load_test_samples()

        # 构建索引
        documents = []
        for sample in samples:
            documents.extend(sample.get("pos", []))
            documents.extend(sample.get("neg", []))

        rag = BaselineRAG(self.model_path, use_gpu=False, batch_size=16)
        rag.build_index(documents)

        # 测试检索
        test_query = samples[0]["query"]
        results = rag.search(test_query, top_k=5)

        if not results:
            raise ValueError("检索结果为空")

        print(f"  - 检索到 {len(results)} 个文档")
        print(f"  - Top-1 分数: {results[0]['score']:.4f}")
        print(f"  - Top-1 文本: {results[0]['text'][:100]}...")

        # 验证分数递减
        for i in range(len(results) - 1):
            if results[i]["score"] < results[i + 1]["score"]:
                raise ValueError("检索结果分数未按降序排列")

        print(f"  - 分数排序验证通过")

    def test_metrics(self):
        """测试评估指标。"""
        # 测试 normalize_answer
        test_cases = [
            ("The quick brown fox", "the quick brown fox"),
            ("  $123,456.78  ", "$123,456.78"),
            ("Hello, World!", "hello, world!"),
        ]

        for input_text, expected in test_cases:
            result = normalize_answer(input_text)
            if result != expected:
                raise ValueError(
                    f"normalize_answer 失败: 输入 '{input_text}' "
                    f"期望 '{expected}' 得到 '{result}'"
                )

        print(f"  - normalize_answer 测试通过")

        # 测试 token_f1
        pred = "The revenue was 123 million"
        gold = "revenue was 123 million dollars"
        f1 = token_f1(pred, gold)

        if not 0 <= f1 <= 1:
            raise ValueError(f"token_f1 返回值超出范围 [0, 1]: {f1}")

        print(f"  - token_f1 测试通过 (F1={f1:.4f})")

    def _load_test_samples(self) -> list[dict]:
        """加载测试样本。"""
        samples = []
        with open(self.test_data_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                sample = json.loads(line)
                samples.append(sample)
                if len(samples) >= self.num_samples:
                    break
        return samples

    def _print_summary(self):
        """打印测试摘要。"""
        print("\n" + "=" * 80)
        print("测试摘要")
        print("=" * 80)

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        total = len(self.results)

        print(f"总计: {total} 个测试")
        print(f"通过: {passed} 个")
        print(f"失败: {failed} 个")

        if self.errors:
            print("\n失败详情:")
            for error in self.errors:
                print(f"  - {error['test']}: {error['error']}")

        print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="RAG 系统端到端集成测试")
    parser.add_argument(
        "--model-path",
        type=str,
        default="BAAI/bge-m3",
        help="嵌入模型路径 (默认: BAAI/bge-m3)",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/splits/test.jsonl",
        help="测试数据路径 (默认: data/splits/test.jsonl)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="快速测试模式 (仅使用 5 个样本)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="完整测试模式 (使用所有样本)",
    )

    args = parser.parse_args()

    # 确定样本数量
    num_samples = 5 if args.quick else (10000 if args.full else 5)

    # 运行测试
    tester = IntegrationTest(
        model_path=args.model_path,
        test_data_path=args.test_data,
        num_samples=num_samples,
    )

    success = tester.run_all_tests()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
