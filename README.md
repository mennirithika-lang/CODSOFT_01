# TITANIC SURVIVAL PREDICTION

This project trains a model to predict whether a passenger survived the Titanic.

Quick start

1. Create a Python environment and install dependencies:

```powershell
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# If script execution is disabled:
#   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
# On Windows (cmd.exe):
#   .venv\Scripts\activate.bat
# On macOS / Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

2. Train a model:

```bash
python src/train.py --data-path Titanic-Dataset.csv --model-out models/model.joblib
```

3. Evaluate the saved model against the CSV:

```bash
python src/evaluate.py --data-path Titanic-Dataset.csv --model models/model.joblib
```

Files

- [src/train.py](src/train.py) — training script
- [src/evaluate.py](src/evaluate.py) — evaluation script
- [src/utils.py](src/utils.py) — preprocessing helpers
- `Titanic-Dataset.csv` — input dataset (place in project root)

Model and artifacts

- Saved model and preprocessing artifacts are written to the path passed with `--model-out` (default `models/model.joblib`).

Notes

- This repository uses a simple preprocessing pipeline and a Random Forest classifier as a baseline. Improve features, try cross-validation, and tune hyperparameters for better performance.

