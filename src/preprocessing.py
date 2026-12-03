"""Text normalization and tokenization for the vec-triage v1 pipeline."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from typing import Optional

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Keep basic negation terms because they can change the meaning of a ticket.
_NEGATIONS = frozenset({"no", "not", "nor", "never", "cannot", "none"})
DEFAULT_STOPWORDS = frozenset(ENGLISH_STOP_WORDS).difference(_NEGATIONS)


def normalize_text(text: str) -> str:
    """Lowercase text and remove HTML, URLs, emails, and punctuation."""
    if not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def tokenize(text: str) -> list[str]:
    """Split normalized text on whitespace."""
    return normalize_text(text).split()


def remove_stopwords(
    tokens: Iterable[str],
    stopwords: Optional[Iterable[str]] = None,
) -> list[str]:
    """Remove stopwords while keeping negation terms by default."""
    stopword_set = DEFAULT_STOPWORDS if stopwords is None else frozenset(stopwords)
    return [token for token in tokens if token not in stopword_set]


def preprocess_text(
    text: str,
    *,
    remove_stops: bool = True,
    stopwords: Optional[Iterable[str]] = None,
) -> str:
    """Normalize, tokenize, and optionally remove stopwords from one record."""
    tokens = tokenize(text)
    if remove_stops:
        tokens = remove_stopwords(tokens, stopwords=stopwords)
    return " ".join(tokens)


def preprocess_series(
    series: pd.Series,
    *,
    remove_stops: bool = True,
    stopwords: Optional[Iterable[str]] = None,
) -> pd.Series:
    """Apply :func:`preprocess_text` to every value in a pandas Series."""
    return series.fillna("").astype(str).map(
        lambda text: preprocess_text(
            text,
            remove_stops=remove_stops,
            stopwords=stopwords,
        )
    )
