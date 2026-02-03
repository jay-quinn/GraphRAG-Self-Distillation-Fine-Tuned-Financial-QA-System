"""GraphRAG 项目配置初始化模块。

生成符合 graphrag 3.0 规范的 settings.yaml 配置文件。
支持多种 LLM 提供商：
- local: 本地 Qwen2.5-7B-Instruct (vLLM)
- gemini: Google Gemini API

嵌入模型部署方式：
- 使用 text-embeddings-inference 或 vLLM 部署 BGE-M3
- 提供 OpenAI 兼容的嵌入 API 端点
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRAPHRAG_ROOT = PROJECT_ROOT / "data" / "graphrag"

ENTITY_TYPES = ["Company", "FinancialMetric", "TimePeriod", "BusinessDimension"]

LLMProvider = Literal["local", "gemini"]


def get_env(key: str, default: str = "") -> str:
    """获取环境变量，支持默认值。"""
    return os.getenv(key, default) or default


def normalize_base_url(url: str) -> str:
    """规范化 API base URL，确保以 /v1 结尾。"""
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def build_settings(use_finetuned: bool = False, llm_provider: LLMProvider = "gemini") -> dict[str, Any]:
    """构建 graphrag settings.yaml 配置字典 (graphrag 3.0 格式)。

    Args:
        use_finetuned: 是否使用微调后的 BGE-M3 模型
        llm_provider: LLM 提供商 ("local" 或 "gemini")

    Returns:
        配置字典
    """
    embedding_base_url = normalize_base_url(get_env("LOCAL_EMBEDDING_BASE_URL", "http://localhost:8001/v1"))

    embedding_model = (
        get_env("FINETUNED_EMBEDDING_MODEL", "bge-m3-finetuned")
        if use_finetuned
        else get_env("EMBEDDING_MODEL_NAME", "bge-m3")
    )

    if llm_provider == "gemini":
        gemini_model = get_env("GEMINI_MODEL", "gemini-2.0-flash")
        completion_model_config = {
            "model_provider": "gemini",
            "model": gemini_model,
            "auth_method": "api_key",
            "api_key": "${GEMINI_API_KEY}",
            "retry": {"type": "exponential_backoff"},
        }
    else:
        llm_base_url = normalize_base_url(get_env("LOCAL_LLM_BASE_URL", "http://localhost:8000/v1"))
        completion_model_config = {
            "model_provider": "openai",
            "model": "qwen2.5-7b-instruct",
            "auth_method": "api_key",
            "api_key": "${LOCAL_LLM_API_KEY}",
            "api_base": llm_base_url,
            "retry": {"type": "exponential_backoff"},
        }

    return {
        "completion_models": {
            "default_completion_model": completion_model_config,
        },
        "embedding_models": {
            "default_embedding_model": {
                "model_provider": "openai",
                "model": embedding_model,
                "auth_method": "api_key",
                "api_key": "${LOCAL_EMBEDDING_API_KEY}",
                "api_base": embedding_base_url,
                "retry": {"type": "exponential_backoff"},
            },
        },
        "input": {"type": "text", "file_pattern": r".*\.md$"},
        "chunking": {
            "type": "tokens",
            "size": 512,
            "overlap": 50,
            "encoding_model": "o200k_base",
        },
        "input_storage": {"type": "file", "base_dir": "input"},
        "output_storage": {"type": "file", "base_dir": "output"},
        "reporting": {"type": "file", "base_dir": "logs"},
        "cache": {
            "type": "json",
            "storage": {"type": "file", "base_dir": "cache"},
        },
        "vector_store": {"type": "lancedb", "db_uri": "output/lancedb"},
        "embed_text": {"embedding_model_id": "default_embedding_model"},
        "extract_graph": {
            "completion_model_id": "default_completion_model",
            "prompt": "prompts/extract_graph.txt",
            "entity_types": ENTITY_TYPES,
            "max_gleanings": 1,
        },
        "summarize_descriptions": {
            "completion_model_id": "default_completion_model",
            "prompt": "prompts/summarize_descriptions.txt",
            "max_length": 500,
        },
        "cluster_graph": {"max_cluster_size": 10},
        "community_reports": {
            "completion_model_id": "default_completion_model",
            "graph_prompt": "prompts/community_report_graph.txt",
            "text_prompt": "prompts/community_report_text.txt",
            "max_length": 2000,
            "max_input_length": 8000,
        },
        "local_search": {
            "completion_model_id": "default_completion_model",
            "embedding_model_id": "default_embedding_model",
            "prompt": "prompts/local_search_system_prompt.txt",
        },
        "global_search": {
            "completion_model_id": "default_completion_model",
            "map_prompt": "prompts/global_search_map_system_prompt.txt",
            "reduce_prompt": "prompts/global_search_reduce_system_prompt.txt",
            "knowledge_prompt": "prompts/global_search_knowledge_system_prompt.txt",
        },
    }


def init_directories() -> None:
    """创建 GraphRAG 所需的目录结构。"""
    dirs = [
        GRAPHRAG_ROOT / "input",
        GRAPHRAG_ROOT / "output",
        GRAPHRAG_ROOT / "logs",
        GRAPHRAG_ROOT / "cache",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print(f"已创建目录结构: {GRAPHRAG_ROOT}")


def write_settings(settings: dict[str, Any], output_path: Path | None = None) -> Path:
    """将配置写入 settings.yaml 文件。

    Args:
        settings: 配置字典
        output_path: 输出路径，默认为 data/graphrag/settings.yaml

    Returns:
        写入的文件路径
    """
    if output_path is None:
        output_path = GRAPHRAG_ROOT / "settings.yaml"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(settings, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    return output_path


def copy_markdown_files(source_dir: Path | None = None) -> int:
    """复制 Markdown 文件到 GraphRAG 输入目录。

    Args:
        source_dir: 源目录，默认为 data/markdown

    Returns:
        复制的文件数量
    """
    if source_dir is None:
        source_dir = PROJECT_ROOT / "data" / "markdown"

    target_dir = GRAPHRAG_ROOT / "input"
    target_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for md_file in source_dir.glob("*.md"):
        shutil.copy2(md_file, target_dir / md_file.name)
        count += 1

    return count


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="初始化 GraphRAG 项目配置")
    parser.add_argument(
        "--use-finetuned",
        action="store_true",
        help="使用微调后的 BGE-M3 嵌入模型",
    )
    parser.add_argument(
        "--llm-provider",
        choices=["local", "gemini"],
        default="gemini",
        help="LLM 提供商: local (本地 vLLM) 或 gemini (Google Gemini API)",
    )
    parser.add_argument(
        "--copy-markdown",
        action="store_true",
        help="复制 Markdown 文件到输入目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="配置文件输出路径 (默认: data/graphrag/settings.yaml)",
    )
    return parser.parse_args()


def main() -> None:
    """主函数：初始化 GraphRAG 配置。"""
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()

    init_directories()

    settings = build_settings(use_finetuned=args.use_finetuned, llm_provider=args.llm_provider)
    output_path = write_settings(settings, args.output)
    print(f"已生成配置文件: {output_path}")

    embedding_model = settings["embedding_models"]["default_embedding_model"]["model"]
    llm_config = settings["completion_models"]["default_completion_model"]
    print(f"嵌入模型: {embedding_model}")
    print(f"LLM 提供商: {llm_config['model_provider']}")
    print(f"LLM 模型: {llm_config['model']}")
    print(f"实体类型: {ENTITY_TYPES}")

    if args.copy_markdown:
        count = copy_markdown_files()
        print(f"已复制 {count} 个 Markdown 文件到输入目录")


if __name__ == "__main__":
    main()
