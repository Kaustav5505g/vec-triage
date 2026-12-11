"""Tests for the v1 TF-IDF feature extraction helpers."""

from src.features import build_tfidf_vectorizer, fit_transform_tfidf


def test_build_tfidf_vectorizer_extracts_bigrams():
    vectorizer = build_tfidf_vectorizer(ngram_range=(1, 2), max_df=1.0)
    matrix = vectorizer.fit_transform(["payment not working", "payment working"])
    vocab = vectorizer.get_feature_names_out()

    assert matrix.shape[0] == 2
    assert "not working" in vocab
    assert "payment not" in vocab


def test_fit_transform_tfidf_respects_unigram_range():
    vectorizer, matrix = fit_transform_tfidf(
        ["payment not working", "refund delayed"],
        ngram_range=(1, 1),
        max_df=1.0,
    )
    vocab = vectorizer.get_feature_names_out()

    assert matrix.shape[0] == 2
    assert "not working" not in vocab
    assert vectorizer.lowercase is False


def test_build_tfidf_vectorizer_supports_binary():
    vectorizer = build_tfidf_vectorizer(
        binary=True,
        ngram_range=(1, 1),
        max_df=1.0,
        sublinear_tf=False,
    )
    matrix = vectorizer.fit_transform(["payment payment refund"])

    assert vectorizer.binary is True
    payment_weight = matrix[0, vectorizer.vocabulary_["payment"]]
    refund_weight = matrix[0, vectorizer.vocabulary_["refund"]]
    assert payment_weight == refund_weight