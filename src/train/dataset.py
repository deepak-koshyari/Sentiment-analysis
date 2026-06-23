"""
Dataset loading and tokenization for fine-tuning.

Uses the `tweet_eval` sentiment dataset from HuggingFace:
  - Label 0: NEGATIVE
  - Label 1: NEUTRAL
  - Label 2: POSITIVE

Dataset sizes:
  - Train:      45,615 examples
  - Validation:  2,000 examples
  - Test:       12,284 examples
"""
from __future__ import annotations

import logging
from typing import Any

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.train.config import config
from src.utils.preprocessing import clean_text

logger = logging.getLogger(__name__)


def load_sentiment_dataset() -> DatasetDict:
    """
    Download and return the tweet_eval sentiment dataset.

    Returns:
        DatasetDict with 'train', 'validation', and 'test' splits.
    """
    logger.info(
        "Loading dataset: %s / %s",
        config.dataset_name,
        config.dataset_config,
    )
    dataset = load_dataset(config.dataset_name, config.dataset_config)
    logger.info("Dataset loaded: %s", dataset)
    return dataset


def get_tokenizer() -> PreTrainedTokenizerBase:
    """Load the tokenizer for the base BERT model."""
    logger.info("Loading tokenizer: %s", config.base_model)
    return AutoTokenizer.from_pretrained(config.base_model)


def tokenize_dataset(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
) -> DatasetDict:
    """
    Tokenize all splits of the dataset.

    Args:
        dataset: Raw DatasetDict from load_sentiment_dataset().
        tokenizer: HuggingFace tokenizer instance.

    Returns:
        Tokenized DatasetDict ready for Trainer.
    """

    def preprocess_fn(examples: dict[str, Any]) -> dict[str, Any]:
        # Clean text before tokenization
        texts = [clean_text(t) for t in examples["text"]]
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=config.max_seq_length,
            padding="max_length",
        )
        return tokenized

    logger.info("Tokenizing dataset (max_length=%d)...", config.max_seq_length)
    tokenized = dataset.map(
        preprocess_fn,
        batched=True,
        batch_size=512,
        remove_columns=["text"],  # keep 'label' column
        desc="Tokenizing",
    )

    # Rename 'label' → 'labels' as expected by HuggingFace Trainer
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")

    logger.info("Tokenization complete.")
    return tokenized


def prepare_datasets() -> tuple[DatasetDict, PreTrainedTokenizerBase]:
    """
    Full pipeline: download → tokenize → return tokenized splits + tokenizer.

    Returns:
        Tuple of (tokenized DatasetDict, tokenizer)
    """
    raw = load_sentiment_dataset()
    tokenizer = get_tokenizer()
    tokenized = tokenize_dataset(raw, tokenizer)
    return tokenized, tokenizer
