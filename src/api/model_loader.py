"""
Model loader for the SentimentAPI.

Strategy:
  1. If `saved_model/` directory contains a fine-tuned model → load it (3-class direct output).
  2. Otherwise → load `nlptown/bert-base-multilingual-uncased-sentiment` from HuggingFace Hub
     and remap its 5-star output to 3 classes (NEGATIVE / NEUTRAL / POSITIVE).

The model is loaded once at application startup as a singleton.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.preprocessing import clean_text, truncate_preview

logger = logging.getLogger(__name__)

# ─── Constants ─────────────────────────────────────────────────────────────────
PRETRAINED_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
SAVED_MODEL_DIR = Path("saved_model")

# Fine-tuned model label mapping (tweet_eval order)
FINE_TUNED_ID2LABEL: dict[int, str] = {
    0: "NEGATIVE",
    1: "NEUTRAL",
    2: "POSITIVE",
}

# nlptown 5-star → 3-class mapping
# 1 star (idx 0) → NEGATIVE
# 2 stars (idx 1) → NEGATIVE
# 3 stars (idx 2) → NEUTRAL
# 4 stars (idx 3) → POSITIVE
# 5 stars (idx 4) → POSITIVE
NLPTOWN_MAPPING: dict[str, list[int]] = {
    "NEGATIVE": [0, 1],
    "NEUTRAL":  [2],
    "POSITIVE": [3, 4],
}


class SentimentModel:
    """Wraps a HuggingFace BERT model for 3-class sentiment inference."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name: str = ""
        self.is_fine_tuned: bool = False
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.max_length: int = 512
        self._load()

    def _load(self) -> None:
        """Load the best available model."""
        if SAVED_MODEL_DIR.exists() and any(SAVED_MODEL_DIR.iterdir()):
            self._load_fine_tuned()
        else:
            self._load_pretrained()

    def _load_fine_tuned(self) -> None:
        """Load locally saved fine-tuned model."""
        logger.info("Loading fine-tuned model from '%s'", SAVED_MODEL_DIR)
        self.tokenizer = AutoTokenizer.from_pretrained(str(SAVED_MODEL_DIR))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(SAVED_MODEL_DIR)
        )
        self.model.to(self.device)
        self.model.eval()
        self.model_name = str(SAVED_MODEL_DIR)
        self.is_fine_tuned = True
        logger.info("Fine-tuned model loaded on device: %s", self.device)

    def _load_pretrained(self) -> None:
        """Load the nlptown pre-trained shortcut model."""
        logger.info("Fine-tuned model not found. Loading pre-trained: %s", PRETRAINED_MODEL)
        self.tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(PRETRAINED_MODEL)
        self.model.to(self.device)
        self.model.eval()
        self.model_name = PRETRAINED_MODEL
        self.is_fine_tuned = False
        logger.info("Pre-trained model loaded on device: %s", self.device)

    # ── Inference ──────────────────────────────────────────────────────────────

    def _tokenize(self, texts: list[str]) -> dict:
        """Tokenize a list of texts into model inputs."""
        cleaned = [clean_text(t) for t in texts]
        return self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )

    def _logits_to_scores(self, logits: torch.Tensor) -> list[dict]:
        """Convert raw logits to 3-class probability dicts."""
        probs = torch.softmax(logits, dim=-1).cpu().numpy()  # shape: (batch, n_classes)
        results = []

        for prob_row in probs:
            if self.is_fine_tuned:
                # Direct 3-class output
                all_scores = {
                    "NEGATIVE": float(prob_row[0]),
                    "NEUTRAL":  float(prob_row[1]),
                    "POSITIVE": float(prob_row[2]),
                }
            else:
                # Map 5-star → 3-class by summing probabilities
                all_scores = {
                    cls: float(sum(prob_row[i] for i in indices))
                    for cls, indices in NLPTOWN_MAPPING.items()
                }

            label = max(all_scores, key=all_scores.get)
            score = all_scores[label]
            results.append({"label": label, "score": score, "all_scores": all_scores})

        return results

    def predict(self, text: str) -> dict:
        """Run inference on a single text string."""
        inputs = self._tokenize([text])
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        result = self._logits_to_scores(outputs.logits)[0]
        result["all_scores"] = {k: round(v, 4) for k, v in result["all_scores"].items()}
        result["score"] = round(result["score"], 4)
        result["text_preview"] = truncate_preview(text)
        return result

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Run inference on a batch of texts (processed together for efficiency)."""
        inputs = self._tokenize(texts)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self._logits_to_scores(outputs.logits)
        for i, r in enumerate(results):
            r["all_scores"] = {k: round(v, 4) for k, v in r["all_scores"].items()}
            r["score"] = round(r["score"], 4)
            r["text_preview"] = truncate_preview(texts[i])
        return results


# ─── Singleton ─────────────────────────────────────────────────────────────────
_model_instance: Optional[SentimentModel] = None


def get_model() -> SentimentModel:
    """Return the globally shared SentimentModel instance."""
    global _model_instance
    if _model_instance is None:
        _model_instance = SentimentModel()
    return _model_instance


def reload_model() -> SentimentModel:
    """Force-reload the model (e.g. after fine-tuning completes)."""
    global _model_instance
    _model_instance = SentimentModel()
    return _model_instance
