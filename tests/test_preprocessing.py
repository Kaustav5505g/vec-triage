"""Tests for the v1 text preprocessing pipeline."""

import pandas as pd

from src.preprocessing import (
    normalize_text,
    preprocess_series,
    preprocess_text,
    remove_stopwords,
    tokenize,
)


def test_normalize_text_removes_noise_and_lowercases():
    text = (
        "<p>Cannot reset password!!! Visit https://example.com "
        "or email help@example.com</p>"
    )
    assert normalize_text(text) == "cannot reset password visit or email"


def test_tokenize_splits_normalized_words():
    assert tokenize("Reset my PASSWORD, please.") == [
        "reset",
        "my",
        "password",
        "please",
    ]


def test_remove_stopwords_accepts_custom_list():
    tokens = ["the", "password", "is", "broken"]
    assert remove_stopwords(tokens, {"the", "is"}) == ["password", "broken"]


def test_preprocess_text_removes_default_stopwords():
    assert preprocess_text("The password reset is broken") == "password reset broken"


def test_preprocess_text_can_keep_stopwords():
    assert (
        preprocess_text("The password is broken", remove_stops=False)
        == "the password is broken"
    )


def test_preprocess_series_handles_missing_values():
    series = pd.Series(["The password is broken", None])
    result = preprocess_series(series)
    assert result.iloc[0] == "password broken"
    assert result.iloc[1] == ""
