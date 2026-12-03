# AGENTS.md

## Scope

`vec-triage` v1 is a lightweight Python ML + NLP baseline. Keep it small and course-friendly.

- Do not introduce `uv`, Docker, Qdrant, FastAPI, or a CLI in v1.
- Add v2-v4 features only when the user explicitly asks.
- Use a standard `venv` and `requirements.txt`.

## Setup and commands

Run commands from the repository root.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verification:

```bash
python -m pytest
python -m pytest tests/test_preprocessing.py::test_preprocess_text_removes_default_stopwords
jupyter notebook notebooks/01_eda_and_cleaning.ipynb
```

## Architecture

- `src/preprocessing.py`: text normalization, tokenization, stopword removal. Keep this dependency-light and testable.
- `src/features.py`: TF-IDF vectorizer construction. Text is already normalized, so `lowercase=False`.
- `src/train.py`: dataset loading, train/test split, model fitting, macro-F1, joblib artifact creation.
- `src/predict.py`: artifact loading and inference helpers.
- `tests/`: pytest tests. Keep tests offline; do not add tests that need NLTK corpus downloads or real datasets.
- `notebooks/`: exploration only. Do not make `src` depend on notebook code.

v1 has no CLI or HTTP layer. Modules expose functions that notebooks and scripts call directly.

## Conventions and gotchas

- Target Python 3.10+ and keep type hints on public functions.
- Preprocess text before passing it to TF-IDF. Do not enable the vectorizer's lowercase behavior.
- Keep `data/raw/`, `data/processed/`, and `models/` out of git; they are local/generated.
- Persist trained artifacts with `joblib`; do not commit them.
- `pytest.ini` adds the repo root to `sys.path` so tests import `src.*` from the repository root.
- Do not add pandas/NumPy/scikit-learn alternatives unless requested; the course stack is fixed for v1.

## Git rules

- Never run `git commit` or `git commit --amend`. The user handles commits.
- Never add `Co-authored-by` trailers to commits or generated text.
- Read-only git commands such as `git status`, `git diff`, and `git log` are fine.

## Read next

See `README.md` for setup, dataset format, roadmap, and the experiment benchmark table.
