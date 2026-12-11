"""Feature extraction utilities for the vec-triage v1 baseline."""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_vectorizer(
    *,
    max_features: int = 20_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
    binary: bool = False,
) -> TfidfVectorizer:
    """Create the TF-IDF vectorizer used by the v1 baseline.

    ``lowercase=False`` because text is normalized by ``src.preprocessing``
    before it reaches the vectorizer.
    """
    return TfidfVectorizer(
        lowercase=False,
        preprocessor=None,
        tokenizer=None,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        binary=binary,
    )


def fit_transform_tfidf(
    texts: Any,
    **vectorizer_kwargs: Any,
) -> tuple[TfidfVectorizer, Any]:
    """Fit a TF-IDF vectorizer and return it with the transformed matrix."""
    vectorizer = build_tfidf_vectorizer(**vectorizer_kwargs)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix
