"""Training helpers for the vec-triage v1 baseline classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from .features import build_tfidf_vectorizer
from .preprocessing import preprocess_series

ModelName = Literal["logistic_regression", "linear_svc"]
DEFAULT_TEXT_COLUMN = "text"
DEFAULT_LABEL_COLUMN = "label"


def load_dataset(
    path: str | Path,
    *,
    text_column: str = DEFAULT_TEXT_COLUMN,
    label_column: str = DEFAULT_LABEL_COLUMN,
) -> pd.DataFrame:
    """Load a CSV or JSONL dataset and validate the required columns."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    suffix = data_path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(data_path)
    elif suffix == ".jsonl":
        frame = pd.read_json(data_path, lines=True)
    else:
        raise ValueError(
            f"Unsupported dataset format {suffix!r}; use .csv or .jsonl"
        )

    missing = {text_column, label_column}.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required column(s): {sorted(missing)}"
        )

    frame = frame[[text_column, label_column]].dropna().reset_index(drop=True)
    if frame.empty:
        raise ValueError("Dataset has no non-null text/label rows")
    return frame


def build_classifier(
    model_name: ModelName = "logistic_regression",
    *,
    random_state: int = 42,
) -> Any:
    """Create one of the supported v1 linear classifiers."""
    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=2_000,
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "linear_svc":
        return LinearSVC(class_weight="balanced", random_state=random_state)
    raise ValueError(
        f"Unknown model {model_name!r}; expected "
        "'logistic_regression' or 'linear_svc'"
    )


def train_baseline(
    frame: pd.DataFrame,
    *,
    text_column: str = DEFAULT_TEXT_COLUMN,
    label_column: str = DEFAULT_LABEL_COLUMN,
    model_name: ModelName = "logistic_regression",
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 20_000,
    ngram_range: tuple[int, int] = (1, 2),
    binary: bool = False,
) -> dict[str, Any]:
    """Train a TF-IDF + linear-model baseline and return an artifact dict."""
    if len(frame) < 4:
        raise ValueError("Need at least four labelled rows to train a baseline")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    texts = preprocess_series(frame[text_column])
    labels = frame[label_column].astype(str)

    n_test = max(1, min(len(frame) - 1, round(len(frame) * test_size)))
    class_counts = labels.value_counts()
    can_stratify = (
        labels.nunique() > 1
        and class_counts.min() >= 2
        and n_test >= labels.nunique()
    )
    stratify = labels if can_stratify else None

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=n_test,
        random_state=random_state,
        stratify=stratify,
    )

    vectorizer = build_tfidf_vectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        binary=binary,
    )
    train_matrix = vectorizer.fit_transform(train_texts)
    test_matrix = vectorizer.transform(test_texts)

    model = build_classifier(model_name, random_state=random_state)
    model.fit(train_matrix, train_labels)
    predictions = model.predict(test_matrix)
    macro_f1 = f1_score(test_labels, predictions, average="macro", zero_division=0)

    return {
        "vectorizer": vectorizer,
        "model": model,
        "text_column": text_column,
        "label_column": label_column,
        "model_name": model_name,
        "metrics": {
            "macro_f1": float(macro_f1),
            "train_rows": int(train_matrix.shape[0]),
            "test_rows": int(test_matrix.shape[0]),
        },
    }


def save_artifact(artifact: dict[str, Any], path: str | Path) -> Path:
    """Persist a trained artifact with joblib and return its path."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    return output_path


def load_artifact(path: str | Path) -> dict[str, Any]:
    """Load a persisted training artifact from disk."""
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact not found: {artifact_path}")
    return joblib.load(artifact_path)