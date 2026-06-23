"""
Unit tests for model loader and preprocessing utilities.

Run:
    pytest tests/test_model.py -v
"""
from __future__ import annotations

import pytest

from src.utils.preprocessing import clean_text, batch_clean, truncate_preview


# ─── Preprocessing Tests ──────────────────────────────────────────────────────

class TestCleanText:

    def test_removes_urls(self):
        result = clean_text("Check this out: https://example.com great site!")
        assert "https://" not in result
        assert "example.com" not in result

    def test_removes_emails(self):
        result = clean_text("Contact us at support@company.org for help.")
        assert "@" not in result

    def test_expands_hashtags(self):
        result = clean_text("Feeling #Happy today!")
        assert "#Happy" not in result
        assert "Happy" in result

    def test_normalizes_whitespace(self):
        result = clean_text("This   has   extra    spaces\n\nand newlines")
        assert "  " not in result

    def test_reduces_repeated_chars(self):
        result = clean_text("I loveeeeeee this product!!!")
        assert "eeeeeeee" not in result

    def test_html_entities_decoded(self):
        result = clean_text("This &amp; that")
        assert "&amp;" not in result
        assert "&" in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_whitespace_only(self):
        result = clean_text("   \n\t  ")
        assert result == ""

    def test_max_length_truncation(self):
        long_text = "word " * 500
        result = clean_text(long_text, max_length=100)
        assert len(result) <= 100

    def test_no_truncation_when_none(self):
        text = "Hello world!"
        result = clean_text(text, max_length=None)
        assert result == text


class TestBatchClean:

    def test_processes_list(self):
        texts = ["Hello!", "Visit https://example.com", "#Happy day"]
        results = batch_clean(texts)
        assert len(results) == 3

    def test_handles_empty_list(self):
        assert batch_clean([]) == []


class TestTruncatePreview:

    def test_short_text_unchanged(self):
        text = "Hello world"
        assert truncate_preview(text) == text

    def test_long_text_truncated(self):
        text = "A" * 200
        result = truncate_preview(text)
        assert result.endswith("...")
        assert len(result) == 83  # 80 + "..."

    def test_custom_max_chars(self):
        text = "This is a longer text that should be truncated"
        result = truncate_preview(text, max_chars=10)
        assert result.endswith("...")


# ─── Model Loader Tests ───────────────────────────────────────────────────────

class TestModelLoader:

    def test_model_loads_successfully(self):
        """Model should load without errors (uses pre-trained shortcut if no saved model)."""
        from src.api.model_loader import get_model
        model = get_model()
        assert model is not None
        assert model.model is not None
        assert model.tokenizer is not None

    def test_device_is_valid(self):
        from src.api.model_loader import get_model
        model = get_model()
        assert model.device in {"cuda", "cpu"}

    def test_predict_returns_correct_keys(self):
        from src.api.model_loader import get_model
        model = get_model()
        result = model.predict("This is a great product!")
        assert "label" in result
        assert "score" in result
        assert "all_scores" in result
        assert "text_preview" in result

    def test_predict_label_is_valid(self):
        from src.api.model_loader import get_model
        model = get_model()
        result = model.predict("I feel neutral about this.")
        assert result["label"] in {"POSITIVE", "NEUTRAL", "NEGATIVE"}

    def test_predict_scores_sum_to_one(self):
        from src.api.model_loader import get_model
        model = get_model()
        result = model.predict("Amazing experience!")
        total = sum(result["all_scores"].values())
        assert abs(total - 1.0) < 0.01

    def test_predict_score_matches_label(self):
        from src.api.model_loader import get_model
        model = get_model()
        result = model.predict("Amazing experience!")
        # The score should equal the all_scores value for the predicted label
        assert abs(result["score"] - result["all_scores"][result["label"]]) < 0.001

    def test_batch_predict_length_matches(self):
        from src.api.model_loader import get_model
        model = get_model()
        texts = ["Great!", "Terrible!", "Okay."]
        results = model.predict_batch(texts)
        assert len(results) == len(texts)

    def test_singleton_returns_same_instance(self):
        from src.api.model_loader import get_model
        model1 = get_model()
        model2 = get_model()
        assert model1 is model2
