"""Tests for the v1 baseline training and artifact helpers."""

import pandas as pd
import pytest

from src.train import (
    build_classifier,
    load_artifact,
    load_dataset,
    save_artifact,
    train_baseline,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "Cannot reset my password on login page",
                "Forgot password link is broken",
                "Charged twice on my monthly invoice",
                "Need a refund for duplicate billing",
                "API returns 500 internal server error",
                "Webhook timeout when sending payload",
            ],
            "label": [
                "auth",
                "auth",
                "billing",
                "billing",
                "infra",
                "infra",
            ],
        }
    )


def test_load_dataset_reads_csv_and_drops_nulls(tmp_path):
    csv_path = tmp_path / "tickets.csv"
    csv_path.write_text(
        "text,label\nReset password,auth\n,billing\nRefund needed,billing\n",
        encoding="utf-8",
    )

    frame = load_dataset(csv_path)
    assert len(frame) == 2
    assert list(frame.columns) == ["text", "label"]


def test_build_classifier_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        build_classifier("random_forest")  # type: ignore[arg-type]


def test_train_baseline_returns_expected_artifact():
    artifact = train_baseline(
        _sample_frame(),
        model_name="logistic_regression",
        test_size=0.33,
        max_features=500,
    )

    assert artifact["model_name"] == "logistic_regression"
    assert "vectorizer" in artifact
    assert "model" in artifact
    assert 0.0 <= artifact["metrics"]["macro_f1"] <= 1.0
    assert artifact["metrics"]["train_rows"] == 4
    assert artifact["metrics"]["test_rows"] == 2


def test_save_and_load_artifact_roundtrip(tmp_path):
    artifact = train_baseline(_sample_frame(), model_name="linear_svc", test_size=0.33)
    saved_path = save_artifact(artifact, tmp_path / "artifacts" / "baseline.joblib")
    loaded = load_artifact(saved_path)

    assert saved_path.exists()
    assert loaded["model_name"] == "linear_svc"
    assert loaded["metrics"] == artifact["metrics"]