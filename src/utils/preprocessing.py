"""
Text preprocessing utilities for the SentimentAPI.
Cleans and normalizes raw input text before tokenization.
"""
from __future__ import annotations

import re
import html
import unicodedata


# ─── Regex Patterns (compiled once) ──────────────────────────────────────────
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_REPEATED_CHARS_RE = re.compile(r"(.)\1{3,}")  # e.g. "sooooo" → "soo"
_WHITESPACE_RE = re.compile(r"\s+")
_SPECIAL_CHARS_RE = re.compile(r"[^\w\s.,!?;:'\"-]", re.UNICODE)


def clean_text(
    text: str,
    *,
    remove_urls: bool = True,
    remove_emails: bool = True,
    remove_mentions: bool = False,
    expand_hashtags: bool = True,
    normalize_whitespace: bool = True,
    max_length: int | None = 512,
) -> str:
    """
    Clean and normalize input text.

    Args:
        text: Raw input text.
        remove_urls: Strip HTTP/HTTPS URLs.
        remove_emails: Strip email addresses.
        remove_mentions: Strip @mentions (useful for tweets).
        expand_hashtags: Convert #hashtag → hashtag.
        normalize_whitespace: Collapse multiple spaces/newlines.
        max_length: Truncate text to this character limit (None = no limit).

    Returns:
        Cleaned text string.
    """
    if not text:
        return ""

    # Decode HTML entities (e.g. &amp; → &)
    text = html.unescape(text)

    # Normalize unicode (e.g. accented chars)
    text = unicodedata.normalize("NFKC", text)

    if remove_urls:
        text = _URL_RE.sub(" ", text)

    if remove_emails:
        text = _EMAIL_RE.sub(" ", text)

    if remove_mentions:
        text = _MENTION_RE.sub(" ", text)

    if expand_hashtags:
        # #SomeTopic → SomeTopic
        text = _HASHTAG_RE.sub(r"\1", text)

    # Reduce excessive repeated characters: "loveeeee" → "lovee"
    text = _REPEATED_CHARS_RE.sub(r"\1\1", text)

    if normalize_whitespace:
        text = _WHITESPACE_RE.sub(" ", text).strip()

    if max_length is not None:
        text = text[:max_length]

    return text


def batch_clean(texts: list[str], **kwargs) -> list[str]:
    """Apply clean_text to a list of texts."""
    return [clean_text(t, **kwargs) for t in texts]


def truncate_preview(text: str, max_chars: int = 80) -> str:
    """Return a short preview of text for display purposes."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."
