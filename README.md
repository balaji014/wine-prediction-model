# Wine Prediction Model 🍷🤖

Predict wine quality using a scikit-learn Random Forest pipeline. Supports classification (default) and regression, and saves reproducible artifacts for later use.

## ⚡ Quickstart
1. Create and activate a virtual env: `python -m venv .venv` then `.venv\Scripts\activate`
2. Install dependencies: `pip install -r requirements.txt`
3. Run training (classification by default): `python train.py`

## 🧪 Train the model
- Switch tasks: `--task classification` or `--task regression`
- Data location: `--data data/wine-prediction.csv`
- Target column: `--target quality` (default)
- Model knobs: `--n-estimators 400`, `--max-depth 0` (0 means None), `--n-jobs -1`
- Split control: `--test-size 0.2`, `--random-state 42`

Examples:
- Classification (default):
  `python train.py --task classification`
- Regression on a custom file:
  `python train.py --task regression --data path/to/wine.csv --target quality`

## 📊 Outputs & metrics
- `artifacts/model.joblib` - serialized pipeline (StandardScaler + RandomForest)
- `artifacts/metrics.json` - config, rows, feature count, and metrics; last classification run scored ~0.69 accuracy on the held-out split.
- Console prints a short summary of the chosen task (accuracy for classification or MAE/RMSE/R2 for regression).

## 🗂️ Data & tracking
- Dataset lives at `data/wine-prediction.csv` and is tracked with DVC (`data/wine-prediction.csv.dvc` -> remote `s3://mlops-demo-balaji-dvc-bucket`).
- If you have access to the remote, refresh data with: `dvc pull data/wine-prediction.csv`
- `data/.gitignore` keeps the raw CSV out of git; artifacts are written to `artifacts/` after each run.

## 🧭 Project structure
- `train.py` - training pipeline (numeric selector -> StandardScaler -> RandomForestClassifier/Regressor)
- `requirements.txt` - Python dependencies
- `data/` - dataset and DVC pointer
- `artifacts/` - latest trained model and metrics
