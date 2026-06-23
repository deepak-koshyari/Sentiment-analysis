"""
Training hyperparameter configuration.
Uses Pydantic Settings so all values can be overridden via .env or environment variables.
"""
from __future__ import annotations

from pathlib import Path
from pydantic import Field, AliasChoices
from pydantic_settings import BaseSettings, SettingsConfigDict


class TrainingConfig(BaseSettings):
    """All fine-tuning hyperparameters — override via .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Base Model ─────────────────────────────────────────────────────────────
    base_model: str = Field(
        default="bert-base-uncased",
        description="HuggingFace model ID to fine-tune.",
    )

    # ── Dataset ────────────────────────────────────────────────────────────────
    dataset_name: str = Field(
        default="cardiffnlp/tweet_eval",
        validation_alias=AliasChoices("dataset_name", "train_dataset"),
        description="HuggingFace dataset name (namespace/name format required for datasets v5+).",
    )
    dataset_config: str = Field(
        default="sentiment",
        description="Dataset config/subset name.",
    )
    num_labels: int = Field(
        default=3,
        description="Number of output classes: 3 (negative/neutral/positive).",
    )
    max_seq_length: int = Field(
        default=128,
        description="Maximum tokenizer sequence length.",
    )

    # ── Output ─────────────────────────────────────────────────────────────────
    output_dir: Path = Field(
        default=Path("saved_model"),
        validation_alias=AliasChoices("output_dir", "train_output_dir"),
        description="Directory where the fine-tuned model is saved.",
    )
    logging_dir: Path = Field(
        default=Path("runs/training_logs"),
        description="TensorBoard log directory.",
    )

    # ── Training Hyperparameters ───────────────────────────────────────────────
    num_train_epochs: int = Field(
        default=5,
        validation_alias=AliasChoices("num_train_epochs", "train_epochs"),
    )
    per_device_train_batch_size: int = Field(
        default=32,
        validation_alias=AliasChoices("per_device_train_batch_size", "train_batch_size"),
    )
    per_device_eval_batch_size: int = Field(
        default=64,
        validation_alias=AliasChoices("per_device_eval_batch_size", "eval_batch_size"),
    )
    learning_rate: float = Field(default=2e-5)
    weight_decay: float = Field(default=0.01)
    warmup_ratio: float = Field(default=0.1)
    gradient_accumulation_steps: int = Field(default=1)
    max_grad_norm: float = Field(default=1.0)

    # ── GPU / Mixed Precision ──────────────────────────────────────────────────
    fp16: bool = Field(
        default=True,
        description="Enable fp16 mixed-precision training (GPU only).",
    )
    dataloader_num_workers: int = Field(
        default=0,
        description="0 required on Windows (no forked DataLoader workers).",
    )

    # ── Evaluation & Checkpointing ─────────────────────────────────────────────
    evaluation_strategy: str = Field(default="epoch")
    save_strategy: str = Field(default="epoch")
    load_best_model_at_end: bool = Field(default=True)
    metric_for_best_model: str = Field(default="f1")
    greater_is_better: bool = Field(default=True)
    save_total_limit: int = Field(
        default=2,
        description="Keep only the 2 best checkpoints to save disk space.",
    )

    # ── Reproducibility ────────────────────────────────────────────────────────
    seed: int = Field(default=42)

    # ── Label Mapping ─────────────────────────────────────────────────────────
    id2label: dict[int, str] = Field(
        default={0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"},
    )
    label2id: dict[str, int] = Field(
        default={"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2},
    )


# Singleton config instance
config = TrainingConfig()
