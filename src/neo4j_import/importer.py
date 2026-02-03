"""GraphRAG 数据导入 Neo4j 主脚本。

将 GraphRAG 输出的 parquet 文件导入 Neo4j 图数据库。
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from neo4j_import.parquet_parser import parse_entities, parse_relationships
from neo4j_import.neo4j_client import Neo4jClient, Neo4jConfig
from neo4j_import import cypher_templates as templates


BATCH_SIZE = 500


def chunk_list(items: list[Any], size: int) -> list[list[Any]]:
    """将列表分割成指定大小的批次。"""
    return [items[i : i + size] for i in range(0, len(items), size)]


def create_indexes(client: Neo4jClient) -> None:
    """创建所有必要的索引。"""
    print("创建索引...")
    for idx_query in templates.ALL_INDEXES:
        try:
            client.execute_write(idx_query)
        except Exception as e:
            print(f"  索引创建跳过 (可能已存在): {e}")
    print("  索引创建完成")


def add_type_labels(client: Neo4jClient) -> None:
    """为实体添加类型标签（Company, FinancialMetric等）。"""
    print("添加类型标签...")
    for label_query in templates.ADD_TYPE_LABELS:
        try:
            client.execute_write(label_query)
        except Exception as e:
            print(f"  标签添加失败: {e}")
    print("  类型标签添加完成")


def convert_relationship_types(client: Neo4jClient) -> None:
    """根据实体类型转换关系类型。"""
    print("转换关系类型...")
    for convert_query in templates.CONVERT_RELATIONSHIP_TYPES:
        try:
            client.execute_write(convert_query)
        except Exception as e:
            print(f"  关系转换失败: {e}")
    print("  关系类型转换完成")


def import_entities(
    client: Neo4jClient,
    entities: list[dict[str, Any]],
    batch_size: int = BATCH_SIZE,
) -> int:
    """批量导入实体节点。

    Returns:
        导入的实体数量
    """
    total = len(entities)
    print(f"导入实体: {total} 条")

    if total == 0:
        print("  无实体需要导入")
        return 0

    batches = chunk_list(entities, batch_size)
    imported = 0

    for i, batch in enumerate(batches, 1):
        client.execute_write(templates.MERGE_ENTITIES, {"batch": batch})
        imported += len(batch)
        progress = imported / total * 100
        print(f"  进度: {imported}/{total} ({progress:.1f}%)", end="\r")

    print(f"  实体导入完成: {imported} 条")
    return imported


def import_relationships(
    client: Neo4jClient,
    relationships: list[dict[str, Any]],
    batch_size: int = BATCH_SIZE,
) -> int:
    """批量导入关系。

    Returns:
        导入的关系数量
    """
    total = len(relationships)
    print(f"导入关系: {total} 条")

    if total == 0:
        print("  无关系需要导入")
        return 0

    batches = chunk_list(relationships, batch_size)
    imported = 0
    failed = 0

    for i, batch in enumerate(batches, 1):
        try:
            client.execute_write(templates.MERGE_RELATIONSHIPS, {"batch": batch})
            imported += len(batch)
        except Exception as e:
            failed += len(batch)
            print(f"\n  批次 {i} 部分失败: {e}")

        progress = (imported + failed) / total * 100
        print(f"  进度: {imported}/{total} ({progress:.1f}%)", end="\r")

    print(f"  关系导入完成: {imported} 条, 失败: {failed} 条")
    return imported


def verify_import(
    client: Neo4jClient,
    expected_entities: int,
    expected_relationships: int,
) -> dict[str, Any]:
    """验证导入数据的完整性。

    Returns:
        验证结果字典
    """
    print("\n验证导入结果...")

    # 统计节点数
    result = client.execute_read(templates.COUNT_ENTITIES)
    actual_entities = result[0]["count"] if result else 0

    # 统计关系数
    result = client.execute_read(templates.COUNT_RELATIONSHIPS)
    actual_relationships = result[0]["count"] if result else 0

    # 按类型统计
    result = client.execute_read(templates.COUNT_ENTITIES_BY_TYPE)
    type_counts = {row["type"]: row["count"] for row in result}

    # 抽样
    samples = client.execute_read(templates.SAMPLE_ENTITIES, {"limit": 5})

    verification = {
        "expected_entities": expected_entities,
        "actual_entities": actual_entities,
        "entity_match": actual_entities == expected_entities,
        "expected_relationships": expected_relationships,
        "actual_relationships": actual_relationships,
        "relationship_match": actual_relationships <= expected_relationships,
        "type_distribution": type_counts,
        "sample_entities": samples,
    }

    print(f"  实体: 期望 {expected_entities}, 实际 {actual_entities}")
    print(f"  关系: 期望 {expected_relationships}, 实际 {actual_relationships}")
    print(f"  类型分布: {type_counts}")

    if not verification["entity_match"]:
        print("  [警告] 实体数量不匹配")
    if not verification["relationship_match"]:
        print("  [警告] 关系数量超出预期")

    return verification


def clear_database(client: Neo4jClient) -> None:
    """清空数据库中的所有数据。"""
    print("清空数据库...")
    client.execute_write(templates.DELETE_ALL)
    print("  数据库已清空")


def run_import(
    entities_path: Path,
    relationships_path: Path,
    clear: bool = False,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """执行完整的导入流程。

    Args:
        entities_path: entities.parquet 路径
        relationships_path: relationships.parquet 路径
        clear: 是否先清空数据库
        batch_size: 批次大小

    Returns:
        导入统计结果
    """
    config = Neo4jConfig.from_env()
    print(f"连接 Neo4j: {config.uri}, 数据库: {config.database}")

    with Neo4jClient(config) as client:
        if not client.verify_connection():
            raise RuntimeError("无法连接到 Neo4j 数据库")
        print("连接成功")

        if clear:
            clear_database(client)

        # 解析数据
        print("\n解析 Parquet 文件...")
        entities = parse_entities(entities_path)
        relationships = parse_relationships(relationships_path)
        print(f"  实体: {len(entities)} 条")
        print(f"  关系: {len(relationships)} 条")

        # 创建索引
        print()
        create_indexes(client)

        # 导入数据
        print()
        imported_entities = import_entities(client, entities, batch_size)
        print()
        imported_relationships = import_relationships(client, relationships, batch_size)

        # 添加类型标签
        print()
        add_type_labels(client)

        # 转换关系类型
        print()
        convert_relationship_types(client)

        # 验证
        verification = verify_import(client, len(entities), len(relationships))

        return {
            "imported_entities": imported_entities,
            "imported_relationships": imported_relationships,
            "verification": verification,
        }


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="将 GraphRAG 输出导入 Neo4j")
    parser.add_argument(
        "--entities",
        type=Path,
        default=None,
        help="entities.parquet 路径 (默认: data/graphrag/output/entities.parquet)",
    )
    parser.add_argument(
        "--relationships",
        type=Path,
        default=None,
        help="relationships.parquet 路径 (默认: data/graphrag/output/relationships.parquet)",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="导入前清空数据库",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"批次大小 (默认: {BATCH_SIZE})",
    )
    return parser.parse_args()


def main() -> None:
    """主函数。"""
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()

    # 默认路径
    output_dir = PROJECT_ROOT / "data" / "graphrag" / "output"
    entities_path = args.entities or output_dir / "entities.parquet"
    relationships_path = args.relationships or output_dir / "relationships.parquet"

    # 检查文件存在
    if not entities_path.exists():
        print(f"错误: 实体文件不存在: {entities_path}")
        sys.exit(1)
    if not relationships_path.exists():
        print(f"错误: 关系文件不存在: {relationships_path}")
        sys.exit(1)

    # 执行导入
    try:
        result = run_import(
            entities_path,
            relationships_path,
            clear=args.clear,
            batch_size=args.batch_size,
        )
        print("\n" + "=" * 50)
        print("导入完成!")
        print(f"  实体: {result['imported_entities']}")
        print(f"  关系: {result['imported_relationships']}")
    except Exception as e:
        print(f"\n导入失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
