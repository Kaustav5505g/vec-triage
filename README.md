<div align="center">
  <a href="https://github.com/Kaustav5505g/vec-triage">
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=30&duration=2800&pause=900&color=58A6FF&center=true&vCenter=true&width=700&lines=VEC-TRIAGE;Intelligent+NLP+Ticket+Triage" alt="VEC-Triage" />
  </a>
</div>

<p align="center">
  <strong>Turn unstructured support data into clear, actionable insights.</strong>
</p>

Lightweight ML + NLP pipeline for triaging text records such as support tickets or incident reports. v1 cleans text, builds TF-IDF features, and trains a linear baseline classifier.

This scaffold intentionally avoids heavy infrastructure. It uses a standard Python virtual environment and `requirements.txt`; there is no web API, CLI, Docker, or vector database in v1.

## Current status

v1 scaffold. The modules are importable and tested without a dataset; add a labelled CSV/JSONL file to `data/raw/` to train a baseline.

## Project structure

```text
vec-triage/
├── data/
│   ├── raw/              # local input data (gitignored)
│   └── processed/        # local derived data (gitignored)
├── models/               # trained joblib artifacts (gitignored)
├── notebooks/
│   └── 01_eda_and_cleaning.ipynb
├── src/
│   ├── features.py       # TF-IDF feature extraction
│   ├── predict.py        # load artifact + inference helpers
│   ├── preprocessing.py  # normalization, tokenization, stopwords
│   └── train.py          # dataset loading, split, fit, metrics
├── tests/
│   └── test_preprocessing.py
├── AGENTS.md
├── README.md
├── pytest.ini
└── requirements.txt
```

`data/raw/`, `data/processed/`, and `models/` are gitignored. Create them locally if they do not exist.

## Setup

### Prerequisites

- Python 3.10+ (3.11 recommended)
- Git

### Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Create local data directories

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force data/raw, data/processed, models | Out-Null
```

macOS / Linux:

```bash
mkdir -p data/raw data/processed models
```

## Dataset contract

v1 expects a `.csv` or `.jsonl` file with at least:

| Column | Purpose | Default name |
|---|---|---|
| text | Input record to classify | `text` |
| label | Target class/category | `label` |

Column names can be overridden in `load_dataset()` and `train_baseline()`.

## v1 workflow

### 1. Clean text

```python
from src.preprocessing import preprocess_text

preprocess_text("Cannot reset password after SSO migration!!!")
```

`src.preprocessing` lowercases text, removes HTML/URLs/emails/punctuation, tokenizes on whitespace, and removes common English stopwords while preserving basic negation terms such as `not` and `never`.

### 2. Train the baseline

```python
from src.train import load_dataset, save_artifact, train_baseline

df = load_dataset("data/raw/tickets.csv", text_column="text", label_column="label")
artifact = train_baseline(
    df,
    text_column="text",
    label_column="label",
    model_name="logistic_regression",  # or "linear_svc"
)
save_artifact(artifact, "models/baseline.joblib")
print(artifact["metrics"])
```

### 3. Predict

```python
from src.predict import load_artifact, predict

artifact = load_artifact("models/baseline.joblib")
print(predict(["Cannot reset password after SSO migration"], artifact))
```

## Testing

Run all tests from the repository root:

```bash
python -m pytest
```

Run the preprocessing test file or one test:

```bash
python -m pytest tests/test_preprocessing.py
python -m pytest tests/test_preprocessing.py::test_preprocess_text_removes_default_stopwords
```

Tests are offline and do not require NLTK downloads or a trained model.

## Notebook

```bash
jupyter notebook notebooks/01_eda_and_cleaning.ipynb
```

## Roadmap

### v1 — Text baseline

- Text preprocessing and normalization
- TF-IDF features
- LogisticRegression / LinearSVC baseline classifier
- Macro-F1 evaluation

### v2 — Metadata feature fusion

- Fuse tabular metadata with text features
- Compare XGBoost / LightGBM against linear baselines

### v3 — Embeddings and duplicate retrieval

- Word2Vec and Sentence-BERT embeddings
- Cosine similarity / FAISS-based duplicate retrieval

### v4 — Serving and UI

- FastAPI inference endpoint
- Minimal user interface

## Experiment Benchmark

Fill this table as experiments are run. Keep one row per evaluated configuration.

| Model | Features | Macro F1 | Latency | Notes |
|---|---|---|---|---|
