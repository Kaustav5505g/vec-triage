"""Inference helpers for the vec-triage v1 baseline classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import joblib
import pandas as pd

from .preprocessing import preprocess_text


def load_artifact(path: str | Path) -> dict[str, Any]:
    """Load a joblib artifact produced by :func:`src.train.train_baseline`."""
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    return joblib.load(artifact_path)


def predict(texts: str | Sequence[str], artifact: dict[str, Any]) -> list[str]:
    """Predict labels for one string or a sequence of strings."""
    values = [texts] if isinstance(texts, str) else list(texts)
    cleaned = [preprocess_text(str(text)) for text in values]
    matrix = artifact["vectorizer"].transform(cleaned)
    return artifact["model"].predict(matrix).tolist()


def predict_dataframe(
    frame: pd.DataFrame,
    artifact: dict[str, Any],
    *,
    text_column: str | None = None,
) -> pd.DataFrame:
    """Return a copy of ``frame`` with a ``prediction`` column."""
    column = text_column or artifact.get("text_column", "text")
    if column not in frame.columns:
        raise ValueError(f"DataFrame is missing text column {column!r}")

    result = frame.copy()
    result["prediction"] = predict(
        result[column].fillna("").astype(str).tolist(),
        artifact,
    )
    return result
