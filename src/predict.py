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


def _resolve_artifact(artifact_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load an artifact if a path is passed and verify required keys exist."""
    artifact = (
        artifact_or_path
        if isinstance(artifact_or_path, dict)
        else load_artifact(artifact_or_path)
    )
    missing = {"vectorizer", "model"}.difference(artifact.keys())
    if missing:
        raise ValueError(f"Artifact is missing required key(s): {sorted(missing)}")
    return artifact


def predict(
    texts: str | Sequence[str],
    artifact_or_path: dict[str, Any] | str | Path,
) -> list[str]:
    """Predict labels for one string or a sequence of strings."""
    artifact = _resolve_artifact(artifact_or_path)
    values = [texts] if isinstance(texts, str) else list(texts)
    if not values:
        return []

    cleaned = [preprocess_text(str(text)) for text in values]
    matrix = artifact["vectorizer"].transform(cleaned)
    return artifact["model"].predict(matrix).tolist()


def predict_dataframe(
    frame: pd.DataFrame,
    artifact_or_path: dict[str, Any] | str | Path,
    *,
    text_column: str | None = None,
) -> pd.DataFrame:
    """Return a copy of ``frame`` with a ``prediction`` column."""
    artifact = _resolve_artifact(artifact_or_path)
    column = text_column or artifact.get("text_column", "text")
    if column not in frame.columns:
        raise ValueError(f"DataFrame is missing text column {column!r}")

    result = frame.copy()
    result["prediction"] = predict(
        result[column].fillna("").astype(str).tolist(),
        artifact,
    )
    return result