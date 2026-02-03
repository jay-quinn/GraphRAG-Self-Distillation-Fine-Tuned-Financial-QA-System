"""BGE-M3 微调配置模块。

提供 FlagEmbedding 框架的训练配置管理，支持：
- 统一微调（dense、sparse、colbert 三种检索模式）
- InfoNCE 对比学习损失
- 单卡 24GB GPU 训练配置

用法:
    from src.finetuning.config import FINANCE_CONFIG
    args = FINANCE_CONFIG.to_cli_args()
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class BgeM3FinetuneConfig:
    """BGE-M3 统一微调配置。"""

    # === 数据配置 ===
    train_data: list[str] = field(default_factory=list)
    cache_path: str = ""
    train_group_size: int = 8
    query_max_len: int = 256
    passage_max_len: int = 512
    pad_to_multiple_of: int = 8
    same_dataset_within_batch: bool = True
    shuffle_ratio: float = 0.0
    small_threshold: int = 0
    drop_threshold: int = 0
    # 检索指令（保持训练和推理一致）
    query_instruction_for_retrieval: str = ""
    passage_instruction_for_retrieval: str = ""
    query_instruction_format: str = "{}{}"
    passage_instruction_format: str = "{}{}"

    # === 模型配置 ===
    model_name_or_path: str = "BAAI/bge-m3"
    cache_dir: str = ""
    output_dir: str = ""
    unified_finetuning: bool = True
    normalize_embeddings: bool = True
    temperature: float = 0.02
    sentence_pooling_method: str = "cls"
    colbert_dim: int = -1
    fix_encoder: bool = False
    trust_remote_code: bool = False

    # === 训练配置 ===
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-5
    num_train_epochs: float = 3.0
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    logging_steps: int = 20
    save_steps: int = 100
    save_total_limit: int = 3
    dataloader_num_workers: int = 2
    dataloader_drop_last: bool = True
    seed: int = 42

    # === 精度配置 ===
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True
    gradient_checkpointing: bool = True

    # === 分布式配置 ===
    negatives_cross_device: bool = False
    sub_batch_size: int | None = 4

    # === 知识蒸馏配置 ===
    knowledge_distillation: bool = False
    kd_loss_type: str = "m3_kd_loss"
    use_self_distill: bool = False
    self_distill_start_step: int = 0

    # === 日志配置 ===
    report_to: str = "none"
    eval_strategy: str = "no"
    overwrite_output_dir: bool = True

    def as_dict(self) -> dict:
        """转换为字典。"""
        return asdict(self)

    def to_cli_args(self) -> list[str]:
        """转换为 FlagEmbedding CLI 参数列表。"""
        args: list[str] = []

        def add_value(flag: str, value: object) -> None:
            if value is None or value == "":
                return
            args.extend([f"--{flag}", str(value)])

        def add_bool(flag: str, value: bool) -> None:
            if value:
                args.append(f"--{flag}")

        def add_list(flag: str, values: list[str]) -> None:
            if values:
                args.append(f"--{flag}")
                args.extend(values)

        # 数据参数
        add_list("train_data", self.train_data)
        add_value("cache_path", self.cache_path)
        add_value("train_group_size", self.train_group_size)
        add_value("query_max_len", self.query_max_len)
        add_value("passage_max_len", self.passage_max_len)
        add_value("pad_to_multiple_of", self.pad_to_multiple_of)
        add_bool("same_dataset_within_batch", self.same_dataset_within_batch)
        add_value("shuffle_ratio", self.shuffle_ratio)
        add_value("small_threshold", self.small_threshold)
        add_value("drop_threshold", self.drop_threshold)
        # 检索指令参数
        add_value("query_instruction_for_retrieval", self.query_instruction_for_retrieval)
        add_value("passage_instruction_for_retrieval", self.passage_instruction_for_retrieval)
        add_value("query_instruction_format", self.query_instruction_format)
        add_value("passage_instruction_format", self.passage_instruction_format)

        # 模型参数
        add_value("model_name_or_path", self.model_name_or_path)
        add_value("cache_dir", self.cache_dir)
        add_value("output_dir", self.output_dir)
        add_bool("unified_finetuning", self.unified_finetuning)
        add_bool("normalize_embeddings", self.normalize_embeddings)
        add_value("temperature", self.temperature)
        add_value("sentence_pooling_method", self.sentence_pooling_method)
        add_value("colbert_dim", self.colbert_dim)
        add_bool("fix_encoder", self.fix_encoder)
        add_bool("trust_remote_code", self.trust_remote_code)

        # 训练参数
        add_value("per_device_train_batch_size", self.per_device_train_batch_size)
        add_value("gradient_accumulation_steps", self.gradient_accumulation_steps)
        add_value("learning_rate", self.learning_rate)
        add_value("num_train_epochs", self.num_train_epochs)
        add_value("warmup_ratio", self.warmup_ratio)
        add_value("weight_decay", self.weight_decay)
        add_value("max_grad_norm", self.max_grad_norm)
        add_value("logging_steps", self.logging_steps)
        add_value("save_steps", self.save_steps)
        add_value("save_total_limit", self.save_total_limit)
        add_value("dataloader_num_workers", self.dataloader_num_workers)
        add_bool("dataloader_drop_last", self.dataloader_drop_last)
        add_value("seed", self.seed)

        # 精度参数
        add_bool("bf16", self.bf16)
        add_bool("fp16", self.fp16)
        add_bool("tf32", self.tf32)
        add_bool("gradient_checkpointing", self.gradient_checkpointing)

        # 分布式参数
        add_bool("negatives_cross_device", self.negatives_cross_device)
        add_value("sub_batch_size", self.sub_batch_size)

        # 知识蒸馏参数
        add_bool("knowledge_distillation", self.knowledge_distillation)
        add_value("kd_loss_type", self.kd_loss_type)
        add_bool("use_self_distill", self.use_self_distill)
        add_value("self_distill_start_step", self.self_distill_start_step)

        # 日志参数
        add_value("report_to", self.report_to)
        add_value("eval_strategy", self.eval_strategy)
        add_bool("overwrite_output_dir", self.overwrite_output_dir)

        return args


def create_finance_config(project_root: Path | str) -> BgeM3FinetuneConfig:
    """创建金融领域问答微调配置。

    Args:
        project_root: 项目根目录路径

    Returns:
        配置好的 BgeM3FinetuneConfig 实例
    """
    root = Path(project_root)
    return BgeM3FinetuneConfig(
        # 数据路径
        train_data=[str(root / "data/splits/train.jsonl")],
        cache_path=str(root / "data/training/cache"),
        # 模型路径
        output_dir=str(root / "models/bge-m3-finance"),
        cache_dir=str(root / ".cache/huggingface"),
        # 金融领域特定配置
        query_max_len=256,
        passage_max_len=512,
        train_group_size=8,
        # 训练配置（针对约 1000 条数据的小数据集，使用较少 epochs 避免过拟合）
        learning_rate=1e-5,
        num_train_epochs=3.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        # 启用统一微调（dense + sparse + colbert）
        unified_finetuning=True,
        # 显存优化（sub_batch_size 应小于 train_group_size）
        gradient_checkpointing=True,
        bf16=True,
        sub_batch_size=4,
    )


# 默认金融领域配置（使用当前工作目录）
FINANCE_CONFIG = create_finance_config(Path(__file__).parent.parent.parent)
