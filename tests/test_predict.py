"""Tests for the v1 baseline inference helpers."""

import pandas as pd
import pytest

from src.predict import load_artifact, predict, predict_dataframe
from src.train import save_artifact, train_baseline


def _trained_artifact() -> dict:
    frame = pd.DataFrame(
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
    return train_baseline(frame, test_size=0.33, max_features=500)


def test_predict_accepts_single_string_and_sequence():
    artifact = _trained_artifact()

    single = predict("Password reset link is broken", artifact)
    batch = predict(["Duplicate billing charge", "Server returns 500 error"], artifact)

    assert len(single) == 1
    assert isinstance(single[0], str)
    assert len(batch) == 2
    assert all(isinstance(label, str) for label in batch)
    assert predict([], artifact) == []


def test_predict_dataframe_adds_prediction_column_without_mutating():
    artifact = _trained_artifact()
    input_df = pd.DataFrame({"text": ["Cannot log in", None]})

    output_df = predict_dataframe(input_df, artifact)

    assert "prediction" not in input_df.columns
    assert "prediction" in output_df.columns
    assert len(output_df) == 2


def test_predict_dataframe_raises_on_missing_column():
    artifact = _trained_artifact()
    bad_df = pd.DataFrame({"body": ["Some ticket"]})

    with pytest.raises(ValueError, match="missing text column"):
        predict_dataframe(bad_df, artifact)


def test_predict_from_saved_artifact_path(tmp_path):
    artifact = _trained_artifact()
    model_path = save_artifact(artifact, tmp_path / "model.joblib")

    loaded = load_artifact(model_path)
    preds = predict(["Invoice refund request"], model_path)

    assert loaded["model_name"] == artifact["model_name"]
    assert len(preds) == 1