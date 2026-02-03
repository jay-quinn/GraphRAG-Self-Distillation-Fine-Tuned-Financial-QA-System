"""GraphRAG Parquet 输出文件解析器。

解析 entities.parquet 和 relationships.parquet，转换为可导入Neo4j的格式。
"""

from pathlib import Path
from typing import Any

import pandas as pd


def _safe_list(value: Any) -> list[str]:
    """将值转换为字符串列表，处理 None 和 NaN。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def _safe_str(value: Any, default: str = "") -> str:
    """安全转换为字符串。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    return str(value)


def _safe_int(value: Any, default: int = 0) -> int:
    """安全转换为整数。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    """安全转换为浮点数。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def parse_entities(path: str | Path) -> list[dict[str, Any]]:
    """解析实体 Parquet 文件。

    Args:
        path: entities.parquet 文件路径

    Returns:
        实体字典列表，每个字典包含:
        - id: UUID 字符串
        - human_readable_id: 整数 ID
        - title: 实体名称
        - type: 实体类型
        - description: 描述
        - text_unit_ids: 关联文本块 ID 列表
        - frequency: 出现频率
        - degree: 图中度数
    """
    df = pd.read_parquet(path)

    records = []
    for _, row in df.iterrows():
        records.append({
            "id": _safe_str(row.get("id")),
            "human_readable_id": _safe_int(row.get("human_readable_id")),
            "title": _safe_str(row.get("title")),
            "type": _safe_str(row.get("type")),
            "description": _safe_str(row.get("description")),
            "text_unit_ids": _safe_list(row.get("text_unit_ids")),
            "frequency": _safe_int(row.get("frequency")),
            "degree": _safe_int(row.get("degree")),
        })

    return records


def parse_relationships(path: str | Path) -> list[dict[str, Any]]:
    """解析关系 Parquet 文件。

    Args:
        path: relationships.parquet 文件路径

    Returns:
        关系字典列表，每个字典包含:
        - id: UUID 字符串
        - human_readable_id: 整数 ID
        - source: 源实体名称
        - target: 目标实体名称
        - description: 关系描述
        - weight: 关系权重
        - combined_degree: 组合度数
        - text_unit_ids: 关联文本块 ID 列表
    """
    df = pd.read_parquet(path)

    records = []
    for _, row in df.iterrows():
        records.append({
            "id": _safe_str(row.get("id")),
            "human_readable_id": _safe_int(row.get("human_readable_id")),
            "source": _safe_str(row.get("source")),
            "target": _safe_str(row.get("target")),
            "description": _safe_str(row.get("description")),
            "weight": _safe_float(row.get("weight")),
            "combined_degree": _safe_int(row.get("combined_degree")),
            "text_unit_ids": _safe_list(row.get("text_unit_ids")),
        })

    return records


def parse_all(
    entities_path: str | Path,
    relationships_path: str | Path,
) -> dict[str, list[dict[str, Any]]]:
    """解析所有 GraphRAG 输出文件。

    Args:
        entities_path: entities.parquet 路径
        relationships_path: relationships.parquet 路径

    Returns:
        包含 entities 和 relationships 键的字典
    """
    return {
        "entities": parse_entities(entities_path),
        "relationships": parse_relationships(relationships_path),
    }


if __name__ == "__main__":
    import json
    from pathlib import Path

    project_root = Path(__file__).parent.parent.parent
    output_dir = project_root / "data" / "graphrag" / "output"

    entities = parse_entities(output_dir / "entities.parquet")
    relationships = parse_relationships(output_dir / "relationships.parquet")

    print(f"实体数量: {len(entities)}")
    print(f"关系数量: {len(relationships)}")

    if entities:
        print("\n示例实体:")
        print(json.dumps(entities[0], indent=2, ensure_ascii=False))

    if relationships:
        print("\n示例关系:")
        print(json.dumps(relationships[0], indent=2, ensure_ascii=False))
