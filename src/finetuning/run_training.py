#!/usr/bin/env python3
"""BGE-M3 微调训练入口脚本。

支持从 YAML 配置文件加载参数，也可通过命令行覆盖。

用法:
    # 使用默认配置
    python run_training.py

    # 指定配置文件
    python run_training.py --config custom_config.yaml

    # 覆盖特定参数
    python run_training.py --learning-rate 5e-6 --num-epochs 3

    # 仅打印命令（不执行）
    python run_training.py --dry-run
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def load_yaml_config(config_path: Path) -> dict:
    """加载 YAML 配置文件。"""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_cli_args(config: dict, project_root: Path) -> list[str]:
    """从配置字典构建 FlagEmbedding CLI 参数。"""
    args: list[str] = []

    def add_value(flag: str, value: object) -> None:
        if value is None or value == "":
            return
        args.extend([f"--{flag}", str(value)])

    def add_bool(flag: str, value: bool) -> None:
        if value:
            args.append(f"--{flag}")

    def add_path(flag: str, path: str) -> None:
        if path:
            full_path = project_root / path if not Path(path).is_absolute() else Path(path)
            args.extend([f"--{flag}", str(full_path)])

    def add_paths(flag: str, paths: list[str]) -> None:
        if paths:
            args.append(f"--{flag}")
            for p in paths:
                full_path = project_root / p if not Path(p).is_absolute() else Path(p)
                args.append(str(full_path))

    # 模型配置
    model = config.get("model", {})
    add_value("model_name_or_path", model.get("name_or_path"))
    add_bool("unified_finetuning", model.get("unified_finetuning", True))
    add_bool("normalize_embeddings", model.get("normalize_embeddings", True))
    add_value("sentence_pooling_method", model.get("sentence_pooling_method"))
    add_value("colbert_dim", model.get("colbert_dim"))
    add_bool("fix_encoder", model.get("fix_encoder", False))
    add_bool("trust_remote_code", model.get("trust_remote_code", False))

    # 数据配置
    data = config.get("data", {})
    add_paths("train_data", data.get("train_data", []))
    add_path("cache_path", data.get("cache_path", ""))
    add_value("train_group_size", data.get("train_group_size"))
    add_value("query_max_len", data.get("query_max_len"))
    add_value("passage_max_len", data.get("passage_max_len"))
    add_value("pad_to_multiple_of", data.get("pad_to_multiple_of"))
    add_bool("same_dataset_within_batch", data.get("same_dataset_within_batch", True))
    add_value("shuffle_ratio", data.get("shuffle_ratio"))
    add_value("small_threshold", data.get("small_threshold"))
    add_value("drop_threshold", data.get("drop_threshold"))
    # 检索指令参数
    add_value("query_instruction_for_retrieval", data.get("query_instruction_for_retrieval"))
    add_value("passage_instruction_for_retrieval", data.get("passage_instruction_for_retrieval"))
    add_value("query_instruction_format", data.get("query_instruction_format"))
    add_value("passage_instruction_format", data.get("passage_instruction_format"))

    # 训练配置
    training = config.get("training", {})
    add_path("output_dir", training.get("output_dir", ""))
    add_value("per_device_train_batch_size", training.get("per_device_train_batch_size"))
    add_value("gradient_accumulation_steps", training.get("gradient_accumulation_steps"))
    add_value("learning_rate", training.get("learning_rate"))
    add_value("num_train_epochs", training.get("num_train_epochs"))
    add_value("warmup_ratio", training.get("warmup_ratio"))
    add_value("weight_decay", training.get("weight_decay"))
    add_value("max_grad_norm", training.get("max_grad_norm"))
    add_value("seed", training.get("seed"))
    add_value("logging_steps", training.get("logging_steps"))
    add_value("save_steps", training.get("save_steps"))
    add_value("save_total_limit", training.get("save_total_limit"))
    add_value("dataloader_num_workers", training.get("dataloader_num_workers"))
    add_bool("dataloader_drop_last", training.get("dataloader_drop_last", True))

    # 对比学习配置
    contrastive = config.get("contrastive", {})
    add_value("temperature", contrastive.get("temperature"))
    add_bool("negatives_cross_device", contrastive.get("negatives_cross_device", False))
    add_value("sub_batch_size", contrastive.get("sub_batch_size"))

    # 知识蒸馏配置
    distillation = config.get("distillation", {})
    if distillation.get("enabled", False):
        args.append("--knowledge_distillation")
        add_value("kd_loss_type", distillation.get("kd_loss_type"))
        add_bool("use_self_distill", distillation.get("use_self_distill", False))
        add_value("self_distill_start_step", distillation.get("self_distill_start_step"))

    # 精度配置
    precision = config.get("precision", {})
    add_bool("bf16", precision.get("bf16", False))
    add_bool("fp16", precision.get("fp16", False))
    add_bool("tf32", precision.get("tf32", False))
    add_bool("gradient_checkpointing", precision.get("gradient_checkpointing", True))

    # 日志配置
    logging_conf = config.get("logging", {})
    add_value("report_to", logging_conf.get("report_to"))
    add_value("eval_strategy", logging_conf.get("eval_strategy"))
    add_bool("overwrite_output_dir", logging_conf.get("overwrite_output_dir", True))

    return args


def main():
    parser = argparse.ArgumentParser(description="BGE-M3 微调训练")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "bge_m3_config.yaml",
        help="YAML 配置文件路径",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅打印命令，不执行")
    parser.add_argument("--learning-rate", type=float, help="覆盖学习率")
    parser.add_argument("--num-epochs", type=float, help="覆盖训练轮数")
    parser.add_argument("--output-dir", type=str, help="覆盖输出目录")
    parser.add_argument("--train-data", type=str, help="覆盖训练数据路径")

    args = parser.parse_args()

    # 加载配置
    if not args.config.exists():
        print(f"错误: 配置文件不存在: {args.config}", file=sys.stderr)
        sys.exit(1)

    config = load_yaml_config(args.config)

    # 命令行参数覆盖
    if args.learning_rate:
        config.setdefault("training", {})["learning_rate"] = args.learning_rate
    if args.num_epochs:
        config.setdefault("training", {})["num_train_epochs"] = args.num_epochs
    if args.output_dir:
        config.setdefault("training", {})["output_dir"] = args.output_dir
    if args.train_data:
        config.setdefault("data", {})["train_data"] = [args.train_data]

    # 项目根目录
    project_root = Path(__file__).parent.parent.parent

    # 验证训练数据
    train_data = config.get("data", {}).get("train_data", [])
    if not train_data:
        print("错误: 未指定训练数据", file=sys.stderr)
        sys.exit(1)

    for data_path in train_data:
        full_path = project_root / data_path if not Path(data_path).is_absolute() else Path(data_path)
        if not full_path.exists():
            print(f"错误: 训练数据不存在: {full_path}", file=sys.stderr)
            sys.exit(1)

    # 构建命令
    cli_args = build_cli_args(config, project_root)
    cmd = [sys.executable, "-m", "FlagEmbedding.finetune.embedder.encoder_only.m3", *cli_args]

    # 打印命令
    print("=" * 60)
    print("BGE-M3 微调训练")
    print("=" * 60)
    print(f"配置文件: {args.config}")
    print(f"项目根目录: {project_root}")
    print("-" * 60)
    print("执行命令:")
    print(" \\\n  ".join(cmd))
    print("=" * 60)

    if args.dry_run:
        print("(dry-run 模式，未实际执行)")
        return

    # 执行训练
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"训练失败，退出码: {e.returncode}", file=sys.stderr)
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("\n训练被用户中断")
        sys.exit(130)


if __name__ == "__main__":
    main()
