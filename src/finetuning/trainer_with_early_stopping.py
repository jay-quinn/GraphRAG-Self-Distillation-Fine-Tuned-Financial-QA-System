#!/usr/bin/env python3
"""BGE-M3 微调训练器（支持早停和验证集评估）。

基于 FlagEmbedding 框架，增加以下功能：
- 验证集评估
- EarlyStoppingCallback（基于验证集 loss）
- 自动加载最佳模型

用法:
    python trainer_with_early_stopping.py --config bge_m3_config.yaml
    python trainer_with_early_stopping.py --train-data train.jsonl --eval-data val.jsonl
"""
from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_yaml_config(config_path: Path) -> dict:
    """加载 YAML 配置文件。"""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_path_list(value: object) -> list[str]:
    """将路径值规范化为列表。"""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def resolve_paths(paths: list[str], project_root: Path) -> list[str]:
    """解析相对路径为绝对路径。"""
    resolved = []
    for path in paths:
        if Path(path).is_absolute():
            resolved.append(str(path))
        else:
            resolved.append(str(project_root / path))
    return resolved


def build_training_args(config: dict, project_root: Path) -> dict:
    """从配置构建训练参数字典。"""
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})
    contrastive_cfg = config.get("contrastive", {})
    distillation_cfg = config.get("distillation", {})
    precision_cfg = config.get("precision", {})
    logging_cfg = config.get("logging", {})

    # 解析数据路径
    train_data = normalize_path_list(data_cfg.get("train_data"))
    eval_data = normalize_path_list(data_cfg.get("eval_data"))
    train_paths = resolve_paths(train_data, project_root)
    eval_paths = resolve_paths(eval_data, project_root)

    # 解析输出目录
    output_dir = training_cfg.get("output_dir", "models/bge-m3-finance")
    if not Path(output_dir).is_absolute():
        output_dir = str(project_root / output_dir)

    cache_path = data_cfg.get("cache_path", "")
    if cache_path and not Path(cache_path).is_absolute():
        cache_path = str(project_root / cache_path)

    return {
        # 模型参数
        "model_name_or_path": model_cfg.get("name_or_path", "BAAI/bge-m3"),
        "unified_finetuning": model_cfg.get("unified_finetuning", True),
        "normalize_embeddings": model_cfg.get("normalize_embeddings", True),
        "sentence_pooling_method": model_cfg.get("sentence_pooling_method", "cls"),
        "colbert_dim": model_cfg.get("colbert_dim", -1),
        "fix_encoder": model_cfg.get("fix_encoder", False),
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
        # 数据参数
        "train_data": train_paths,
        "eval_data": eval_paths,
        "cache_path": cache_path,
        "train_group_size": data_cfg.get("train_group_size", 8),
        "query_max_len": data_cfg.get("query_max_len", 256),
        "passage_max_len": data_cfg.get("passage_max_len", 512),
        "pad_to_multiple_of": data_cfg.get("pad_to_multiple_of", 8),
        "same_dataset_within_batch": data_cfg.get("same_dataset_within_batch", True),
        "shuffle_ratio": data_cfg.get("shuffle_ratio", 0.0),
        "small_threshold": data_cfg.get("small_threshold", 0),
        "drop_threshold": data_cfg.get("drop_threshold", 0),
        "query_instruction_for_retrieval": data_cfg.get("query_instruction_for_retrieval"),
        "passage_instruction_for_retrieval": data_cfg.get("passage_instruction_for_retrieval"),
        "query_instruction_format": data_cfg.get("query_instruction_format", "{}{}"),
        "passage_instruction_format": data_cfg.get("passage_instruction_format", "{}{}"),
        # 训练参数
        "output_dir": output_dir,
        "per_device_train_batch_size": training_cfg.get("per_device_train_batch_size", 1),
        "per_device_eval_batch_size": training_cfg.get("per_device_eval_batch_size", 1),
        "gradient_accumulation_steps": training_cfg.get("gradient_accumulation_steps", 16),
        "learning_rate": training_cfg.get("learning_rate", 1e-5),
        "num_train_epochs": training_cfg.get("num_train_epochs", 10),
        "warmup_ratio": training_cfg.get("warmup_ratio", 0.1),
        "weight_decay": training_cfg.get("weight_decay", 0.01),
        "max_grad_norm": training_cfg.get("max_grad_norm", 1.0),
        "seed": training_cfg.get("seed", 42),
        "logging_steps": training_cfg.get("logging_steps", 20),
        "save_steps": training_cfg.get("save_steps", 100),
        "save_total_limit": training_cfg.get("save_total_limit", 3),
        "dataloader_num_workers": training_cfg.get("dataloader_num_workers", 2),
        "dataloader_drop_last": training_cfg.get("dataloader_drop_last", True),
        # 评估参数
        "eval_strategy": training_cfg.get("eval_strategy", "steps"),
        "eval_steps": training_cfg.get("eval_steps", 100),
        "save_strategy": training_cfg.get("save_strategy", "steps"),
        "load_best_model_at_end": training_cfg.get("load_best_model_at_end", True),
        "metric_for_best_model": training_cfg.get("metric_for_best_model", "eval_loss"),
        "greater_is_better": training_cfg.get("greater_is_better", False),
        "early_stopping_patience": training_cfg.get("early_stopping_patience", 3),
        # 对比学习参数
        "temperature": contrastive_cfg.get("temperature", 0.02),
        "negatives_cross_device": contrastive_cfg.get("negatives_cross_device", False),
        "sub_batch_size": contrastive_cfg.get("sub_batch_size", 4),
        # 知识蒸馏参数
        "knowledge_distillation": distillation_cfg.get("enabled", False),
        "kd_loss_type": distillation_cfg.get("kd_loss_type", "m3_kd_loss"),
        "use_self_distill": distillation_cfg.get("use_self_distill", False),
        "self_distill_start_step": distillation_cfg.get("self_distill_start_step", 0),
        # 精度参数
        "bf16": precision_cfg.get("bf16", True),
        "fp16": precision_cfg.get("fp16", False),
        "tf32": precision_cfg.get("tf32", True),
        "gradient_checkpointing": precision_cfg.get("gradient_checkpointing", True),
        # 日志参数
        "report_to": logging_cfg.get("report_to", "tensorboard"),
        "overwrite_output_dir": logging_cfg.get("overwrite_output_dir", True),
    }


def run_training(args_dict: dict, dry_run: bool = False) -> None:
    """执行训练。"""
    # 延迟导入，避免启动时加载大型库
    import torch
    import torch.distributed as dist
    from transformers import EarlyStoppingCallback

    from FlagEmbedding.abc.finetune.embedder.AbsDataset import (
        AbsEmbedderSameDatasetTrainDataset,
        AbsEmbedderTrainDataset,
        EmbedderTrainerCallbackForDataRefresh,
    )
    from FlagEmbedding.finetune.embedder.encoder_only.m3.modeling import EncoderOnlyEmbedderM3Model
    from FlagEmbedding.finetune.embedder.encoder_only.m3.runner import EncoderOnlyEmbedderM3Runner
    from FlagEmbedding.finetune.embedder.encoder_only.m3.trainer import EncoderOnlyEmbedderM3Trainer

    # 初始化分布式环境（即使是单卡训练也需要）
    if not dist.is_initialized():
        import random
        port = random.randint(29500, 30000)
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=1, rank=0)

    # 验证数据路径
    for path in args_dict["train_data"]:
        if not Path(path).exists():
            logger.error(f"训练数据不存在: {path}")
            sys.exit(1)

    eval_data = args_dict.get("eval_data", [])
    for path in eval_data:
        if not Path(path).exists():
            logger.error(f"验证数据不存在: {path}")
            sys.exit(1)

    if dry_run:
        logger.info("Dry-run 模式，打印配置后退出")
        for key, value in sorted(args_dict.items()):
            logger.info(f"  {key}: {value}")
        return

    # 创建数据参数类
    class DataArgs:
        def __init__(self, d: dict):
            self.train_data = d["train_data"]
            self.cache_path = d.get("cache_path")
            self.train_group_size = d["train_group_size"]
            self.query_max_len = d["query_max_len"]
            self.passage_max_len = d["passage_max_len"]
            self.pad_to_multiple_of = d.get("pad_to_multiple_of")
            self.max_example_num_per_dataset = 100000000
            self.query_instruction_for_retrieval = d.get("query_instruction_for_retrieval")
            self.query_instruction_format = d.get("query_instruction_format", "{}{}")
            self.knowledge_distillation = d.get("knowledge_distillation", False)
            self.passage_instruction_for_retrieval = d.get("passage_instruction_for_retrieval")
            self.passage_instruction_format = d.get("passage_instruction_format", "{}{}")
            self.shuffle_ratio = d.get("shuffle_ratio", 0.0)
            self.same_dataset_within_batch = d.get("same_dataset_within_batch", False)
            self.small_threshold = d.get("small_threshold", 0)
            self.drop_threshold = d.get("drop_threshold", 0)

    # 创建模型参数类
    class ModelArgs:
        def __init__(self, d: dict):
            self.model_name_or_path = d["model_name_or_path"]
            self.config_name = None
            self.tokenizer_name = None
            self.cache_dir = None
            self.trust_remote_code = d.get("trust_remote_code", False)
            self.token = os.getenv("HF_TOKEN")
            self.colbert_dim = d.get("colbert_dim", -1)

    # 创建训练参数类
    class TrainingArgs:
        def __init__(self, d: dict):
            # 基本训练参数
            self.output_dir = d["output_dir"]
            self.per_device_train_batch_size = d["per_device_train_batch_size"]
            self.per_device_eval_batch_size = d.get("per_device_eval_batch_size", 1)
            self.gradient_accumulation_steps = d["gradient_accumulation_steps"]
            self.learning_rate = d["learning_rate"]
            self.num_train_epochs = d["num_train_epochs"]
            self.warmup_ratio = d["warmup_ratio"]
            self.weight_decay = d["weight_decay"]
            self.max_grad_norm = d["max_grad_norm"]
            self.seed = d["seed"]
            self.logging_steps = d["logging_steps"]
            self.save_steps = d["save_steps"]
            self.save_total_limit = d["save_total_limit"]
            self.dataloader_num_workers = d["dataloader_num_workers"]
            self.dataloader_drop_last = d["dataloader_drop_last"]
            # 评估参数（HuggingFace Trainer 使用 evaluation_strategy）
            eval_strategy = d.get("eval_strategy", "steps")
            self.eval_strategy = eval_strategy
            self.evaluation_strategy = eval_strategy  # HF Trainer 别名
            self.eval_steps = d.get("eval_steps", 100)
            save_strategy = d.get("save_strategy", "steps")
            self.save_strategy = save_strategy
            self.load_best_model_at_end = d.get("load_best_model_at_end", True)
            self.metric_for_best_model = d.get("metric_for_best_model", "eval_loss")
            self.greater_is_better = d.get("greater_is_better", False)
            # 对比学习参数
            self.temperature = d["temperature"]
            self.negatives_cross_device = d["negatives_cross_device"]
            self.sub_batch_size = d["sub_batch_size"]
            self.sentence_pooling_method = d.get("sentence_pooling_method", "cls")
            self.normalize_embeddings = d.get("normalize_embeddings", True)
            # M3 特定参数
            self.unified_finetuning = d.get("unified_finetuning", True)
            self.use_self_distill = d.get("use_self_distill", False)
            self.self_distill_start_step = d.get("self_distill_start_step", -1)
            self.fix_encoder = d.get("fix_encoder", False)
            self.fix_position_embedding = False
            # 知识蒸馏参数
            self.knowledge_distillation = d.get("knowledge_distillation", False)
            self.kd_loss_type = d.get("kd_loss_type", "kl_div")
            # 精度参数
            self.bf16 = d["bf16"]
            self.fp16 = d["fp16"]
            self.tf32 = d.get("tf32", True)
            self.gradient_checkpointing = d["gradient_checkpointing"]
            # 日志参数
            self.report_to = d.get("report_to", "tensorboard")
            self.overwrite_output_dir = d.get("overwrite_output_dir", True)
            self.resume_from_checkpoint = None
            # 其他必需参数
            self.local_rank = int(os.environ.get("LOCAL_RANK", -1))
            self.ddp_backend = None
            self.fsdp = []
            self.fsdp_config = None
            self.deepspeed = None
            # 设备相关参数
            import torch
            if torch.cuda.is_available():
                if self.local_rank >= 0:
                    self.device = torch.device("cuda", self.local_rank)
                else:
                    self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
            self.n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
            # 分布式训练参数
            self.world_size = 1
            self.process_index = 0
            self.local_process_index = 0
            self.should_log = True
            self.should_save = True
            # 训练/评估模式标志
            self.do_train = True
            self.do_eval = len(d.get("eval_data", [])) > 0
            self.batch_eval_metrics = False

    model_args = ModelArgs(args_dict)
    data_args = DataArgs(args_dict)
    training_args = TrainingArgs(args_dict)

    logger.info("=" * 60)
    logger.info("BGE-M3 微调训练（支持早停）")
    logger.info("=" * 60)
    logger.info(f"模型: {model_args.model_name_or_path}")
    logger.info(f"训练数据: {data_args.train_data}")
    logger.info(f"验证数据: {eval_data}")
    logger.info(f"输出目录: {training_args.output_dir}")
    logger.info(f"早停 patience: {args_dict.get('early_stopping_patience', 3)}")
    logger.info("=" * 60)

    # 使用 FlagEmbedding 的 Runner 加载模型和 tokenizer
    runner = EncoderOnlyEmbedderM3Runner(model_args, data_args, training_args)

    # 创建验证数据集
    eval_dataset = None
    if eval_data:
        eval_data_args = copy.deepcopy(data_args)
        eval_data_args.train_data = eval_data
        eval_data_args.same_dataset_within_batch = False
        eval_dataset = AbsEmbedderTrainDataset(eval_data_args, runner.tokenizer)
        logger.info(f"验证集大小: {len(eval_dataset)}")

    # 构建回调
    callbacks = []
    if eval_dataset and args_dict.get("early_stopping_patience"):
        patience = args_dict["early_stopping_patience"]
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))
        logger.info(f"启用早停回调，patience={patience}")

    # 创建 Trainer
    trainer = EncoderOnlyEmbedderM3Trainer(
        model=runner.model,
        args=runner.training_args,
        train_dataset=runner.train_dataset,
        eval_dataset=eval_dataset,
        data_collator=runner.data_collator,
        tokenizer=runner.tokenizer,
        callbacks=callbacks,
    )

    # 添加数据刷新回调
    if data_args.same_dataset_within_batch:
        trainer.add_callback(EmbedderTrainerCallbackForDataRefresh(runner.train_dataset))

    # 开始训练
    logger.info("开始训练...")
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    # 保存最终模型
    logger.info(f"保存模型到: {training_args.output_dir}")
    trainer.save_model()

    logger.info("=" * 60)
    logger.info("训练完成!")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="BGE-M3 微调训练（支持早停）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "bge_m3_config.yaml",
        help="YAML 配置文件路径",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅打印配置，不执行训练")
    parser.add_argument("--model-name-or-path", type=str, help="覆盖模型名称或路径")
    parser.add_argument("--learning-rate", type=float, help="覆盖学习率")
    parser.add_argument("--num-epochs", type=float, help="覆盖训练轮数")
    parser.add_argument("--output-dir", type=str, help="覆盖输出目录")
    parser.add_argument("--train-data", type=str, help="覆盖训练数据路径")
    parser.add_argument("--eval-data", type=str, help="覆盖验证数据路径")
    parser.add_argument("--early-stopping-patience", type=int, help="早停 patience")

    args = parser.parse_args()

    # 加载配置
    if not args.config.exists():
        logger.error(f"配置文件不存在: {args.config}")
        sys.exit(1)

    config = load_yaml_config(args.config)

    # 命令行参数覆盖
    if args.model_name_or_path:
        config.setdefault("model", {})["name_or_path"] = args.model_name_or_path
    if args.learning_rate:
        config.setdefault("training", {})["learning_rate"] = args.learning_rate
    if args.num_epochs:
        config.setdefault("training", {})["num_train_epochs"] = args.num_epochs
    if args.output_dir:
        config.setdefault("training", {})["output_dir"] = args.output_dir
    if args.train_data:
        config.setdefault("data", {})["train_data"] = [args.train_data]
    if args.eval_data:
        config.setdefault("data", {})["eval_data"] = [args.eval_data]
    if args.early_stopping_patience is not None:
        config.setdefault("training", {})["early_stopping_patience"] = args.early_stopping_patience

    # 项目根目录
    project_root = Path(__file__).parent.parent.parent

    # 构建训练参数
    training_args = build_training_args(config, project_root)

    # 执行训练
    try:
        run_training(training_args, dry_run=args.dry_run)
    except KeyboardInterrupt:
        logger.info("训练被用户中断")
        sys.exit(130)


if __name__ == "__main__":
    main()
