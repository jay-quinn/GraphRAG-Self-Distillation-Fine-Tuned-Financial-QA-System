"""验证微调 BGE-M3 模型加载正确性。

检查项:
1. 模型文件完整性（config.json, model.safetensors, tokenizer）
2. 模型可正常加载
3. 嵌入向量输出维度正确
4. Dense/Sparse/ColBERT 三种模式均可用
"""
from __future__ import annotations

import sys
from pathlib import Path


def verify_model_files(model_path: Path) -> bool:
    """验证模型文件完整性。"""
    required_files = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]

    print("=== 检查模型文件完整性 ===")
    all_exist = True
    for filename in required_files:
        file_path = model_path / filename
        exists = file_path.exists()
        status = "OK" if exists else "MISSING"
        print(f"  {filename}: {status}")
        if not exists:
            all_exist = False

    return all_exist


def verify_model_loading(model_path: str) -> bool:
    """验证模型可正常加载并生成嵌入。"""
    print("\n=== 加载微调模型 ===")

    try:
        from FlagEmbedding import BGEM3FlagModel

        model = BGEM3FlagModel(model_path, use_fp16=True)
        print(f"  模型加载成功: {model_path}")
    except Exception as e:
        print(f"  模型加载失败: {e}")
        return False

    test_queries = [
        "What was Apple's revenue in 2019?",
        "公司2020年第四季度的净利润是多少?",
    ]
    test_passages = [
        "Apple Inc. reported total revenue of $260.2 billion for fiscal year 2019.",
        "The company reported net income of $15.7 billion in Q4 2020.",
    ]

    print("\n=== 测试 Dense 嵌入 ===")
    try:
        query_emb = model.encode(test_queries, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        passage_emb = model.encode(test_passages, return_dense=True, return_sparse=False, return_colbert_vecs=False)

        dense_q = query_emb["dense_vecs"]
        dense_p = passage_emb["dense_vecs"]

        print(f"  Query 嵌入维度: {dense_q.shape}")
        print(f"  Passage 嵌入维度: {dense_p.shape}")

        if dense_q.shape[1] != 1024:
            print(f"  警告: 嵌入维度异常，期望 1024，实际 {dense_q.shape[1]}")
            return False
        print("  Dense 模式: OK")
    except Exception as e:
        print(f"  Dense 模式失败: {e}")
        return False

    print("\n=== 测试 Sparse 嵌入 ===")
    try:
        sparse_emb = model.encode(test_queries[:1], return_dense=False, return_sparse=True, return_colbert_vecs=False)
        sparse_vec = sparse_emb["lexical_weights"]
        print(f"  Sparse 向量示例: {len(sparse_vec[0])} tokens with weights")
        print("  Sparse 模式: OK")
    except Exception as e:
        print(f"  Sparse 模式失败: {e}")
        return False

    print("\n=== 测试 ColBERT 嵌入 ===")
    try:
        colbert_emb = model.encode(test_queries[:1], return_dense=False, return_sparse=False, return_colbert_vecs=True)
        colbert_vec = colbert_emb["colbert_vecs"]
        print(f"  ColBERT 向量形状: {colbert_vec[0].shape}")
        print("  ColBERT 模式: OK")
    except Exception as e:
        print(f"  ColBERT 模式失败: {e}")
        return False

    print("\n=== 测试相似度计算 ===")
    try:
        import numpy as np

        similarity = np.dot(dense_q[0], dense_p[0])
        print(f"  Query-Passage 相似度: {similarity:.4f}")

        # 验证相似度在合理范围内
        if -1 <= similarity <= 1:
            print("  相似度范围: OK (已归一化)")
        else:
            print(f"  警告: 相似度 {similarity} 不在 [-1, 1] 范围内")
    except Exception as e:
        print(f"  相似度计算失败: {e}")
        return False

    return True


def compare_with_original() -> bool:
    """与原始 BGE-M3 模型对比嵌入差异。"""
    print("\n=== 对比原始模型与微调模型 ===")

    try:
        from FlagEmbedding import BGEM3FlagModel
        import numpy as np

        project_root = Path(__file__).parent.parent.parent
        finetuned_path = str(project_root / "models/bge-m3-finance")

        print("  加载微调模型...")
        finetuned_model = BGEM3FlagModel(finetuned_path, use_fp16=True)

        print("  加载原始模型...")
        original_model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

        test_query = "What was the company's net income for fiscal year 2019?"
        finetuned_emb = finetuned_model.encode([test_query], return_dense=True)["dense_vecs"][0]
        original_emb = original_model.encode([test_query], return_dense=True)["dense_vecs"][0]

        diff = np.linalg.norm(finetuned_emb - original_emb)
        cosine_sim = np.dot(finetuned_emb, original_emb)

        print(f"  嵌入差异 (L2 norm): {diff:.4f}")
        print(f"  嵌入相似度 (cosine): {cosine_sim:.4f}")

        if diff > 0.01:
            print("  结论: 微调模型与原始模型有明显差异，微调有效")
        else:
            print("  警告: 微调模型与原始模型差异过小，可能未正确微调")

        return True
    except Exception as e:
        print(f"  对比测试失败: {e}")
        return False


def main() -> int:
    """执行完整验证流程。"""
    project_root = Path(__file__).parent.parent.parent
    model_path = project_root / "models/bge-m3-finance"

    print(f"模型路径: {model_path}\n")

    # 验证文件
    if not verify_model_files(model_path):
        print("\n文件完整性检查失败!")
        return 1

    # 验证加载
    if not verify_model_loading(str(model_path)):
        print("\n模型加载验证失败!")
        return 1

    # 对比原始模型（可选）
    print("\n是否与原始模型对比? (需要下载原始模型，可能较慢)")
    # compare_with_original()  # 按需启用

    print("\n" + "=" * 50)
    print("验证通过: 微调模型加载正确!")
    print("=" * 50)
    return 0


if __name__ == "__main__":
    sys.exit(main())
