"""
GPU-accelerated fine-tuning script for BERT sentiment classifier.

Run from project root:
    python -m src.train.train

Features:
  - Mixed-precision fp16 training (NVIDIA GPU)
  - HuggingFace Trainer API with best-checkpoint selection
  - Accuracy + Macro F1 evaluation metrics
  - Saves final model to `saved_model/` directory
"""
from __future__ import annotations

import logging
import os
import sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
torch.cuda.empty_cache()
# Force UTF-8 output on Windows to avoid cp1252 encoding crashes
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Import evaluate and datasets first to avoid DLL/C-extension load order issues on Windows (pyarrow crash)
import evaluate
import datasets

import numpy as np
import torch
from dotenv import load_dotenv
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.train.config import config
from src.train.dataset import prepare_datasets

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─── Metrics ──────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred) -> dict[str, float]:
    """Compute accuracy and macro-F1 for evaluation."""
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=predictions, references=labels)
    f1 = f1_metric.compute(
        predictions=predictions, references=labels, average="macro"
    )
    return {"accuracy": acc["accuracy"], "f1": f1["f1"]}


# ─── Main Training Function ────────────────────────────────────────────────────

def train() -> None:
    """Full fine-tuning pipeline."""

    # Load .env and authenticate with HuggingFace
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if hf_token and hf_token != "your_token_here":
        try:
            from huggingface_hub import login
            login(token=hf_token, add_to_git_credential=False)
            logger.info("HuggingFace: authenticated with HF_TOKEN")
        except Exception as e:
            logger.warning("HuggingFace login failed (non-critical): %s", e)

    set_seed(config.seed)

    # ── GPU check ──────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logger.warning(
            "CUDA not detected! Training on CPU will be very slow. "
            "Make sure your GPU drivers and PyTorch CUDA build are correct."
        )
    else:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info("GPU detected: %s (%.1f GB VRAM)", gpu_name, gpu_mem)

    # ── Data preparation ───────────────────────────────────────────────────────
    logger.info("=== Preparing dataset ===")
    tokenized_datasets, tokenizer = prepare_datasets()

    train_dataset = tokenized_datasets["train"]
    eval_dataset = tokenized_datasets["validation"]
    test_dataset = tokenized_datasets["test"]

    logger.info(
        "Dataset sizes | Train: %d | Val: %d | Test: %d",
        len(train_dataset), len(eval_dataset), len(test_dataset),
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    logger.info("=== Loading base model: %s ===", config.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=config.num_labels,
        id2label=config.id2label,
        label2id=config.label2id,
        ignore_mismatched_sizes=True,
    )

    # ── Training Arguments ────────────────────────────────────────────────────
    use_fp16 = config.fp16 and device == "cuda"
    training_args = TrainingArguments(
        output_dir=str(config.output_dir),
        logging_dir=str(config.logging_dir),

        # Epochs & batch sizes
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,

        # Optimizer
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        max_grad_norm=config.max_grad_norm,
        gradient_accumulation_steps=config.gradient_accumulation_steps,

        # Mixed precision (GPU only)
        fp16=use_fp16,

        # Evaluation & saving
        eval_strategy=config.evaluation_strategy,
        save_strategy=config.save_strategy,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
        save_total_limit=config.save_total_limit,

        # Logging
        logging_steps=50,
        report_to="none",  # disable wandb/tensorboard by default

        # DataLoader (0 required on Windows)
        dataloader_num_workers=config.dataloader_num_workers,

        # Reproducibility
        seed=config.seed,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # ── Train ────────────────────────────────────────────────────────────────
    logger.info("=== Starting fine-tuning ===")
    logger.info(
        "Config | epochs=%d, batch=%d, lr=%g, fp16=%s",
        config.num_train_epochs,
        config.per_device_train_batch_size,
        config.learning_rate,
        use_fp16,
    )

    train_result = trainer.train()

    logger.info("=== Training complete ===")
    logger.info("Train metrics: %s", train_result.metrics)

    # ── Evaluate on test set ──────────────────────────────────────────────────
    logger.info("=== Evaluating on test set ===")
    test_metrics = trainer.evaluate(test_dataset, metric_key_prefix="test")
    logger.info("Test metrics: %s", test_metrics)

    # ── Save model & tokenizer ────────────────────────────────────────────────
    logger.info("=== Saving model to '%s' ===", config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))

    # Save metrics summary
    metrics_path = config.output_dir / "training_metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("=== Training Metrics ===\n")
        for k, v in train_result.metrics.items():
            f.write(f"{k}: {v}\n")
        f.write("\n=== Test Metrics ===\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v}\n")

    logger.info("Model saved. Metrics written to '%s'", metrics_path)
    logger.info("Fine-tuning pipeline complete!")


if __name__ == "__main__":
    train()
