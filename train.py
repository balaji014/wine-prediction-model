import argparse
import json
import os
from dataclasses import asdict, dataclass

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainConfig:
    data_path: str
    target_col: str
    task: str
    test_size: float
    random_state: int
    n_estimators: int
    max_depth: int | None
    n_jobs: int


def read_wine_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path, sep=None, engine="python")  # auto-detect delimiter


def build_pipeline(task: str, n_estimators: int, max_depth: int | None, n_jobs: int) -> Pipeline:
    # ?. Built-in selector (picklable) instead of local function
    numeric_selector = make_column_selector(dtype_include=np.number)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_selector),
        ],
        remainder="drop",  # dataset is numeric; keeping it simple
        verbose_feature_names_out=False,
    )

    if task == "regression":
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=n_jobs,
        )
    else:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=n_jobs,
            class_weight="balanced",  # ?. helps imbalance a bit
        )

    return Pipeline([("preprocess", preprocessor), ("model", model)])


def evaluate_regression(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_classification(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        # ?. zero_division prevents the warning from spamming output
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/wine-prediction.csv")
    parser.add_argument("--target", default="quality")
    parser.add_argument("--task", choices=["regression", "classification"], default="classification")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-depth", type=int, default=0, help="0 means None")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--tracking-uri", default="http://localhost:7006")
    parser.add_argument("--experiment-name", default="wine_prediction")
    parser.add_argument("--run-name", default="")
    args = parser.parse_args()

    cfg = TrainConfig(
        data_path=args.data,
        target_col=args.target,
        task=args.task,
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        max_depth=None if args.max_depth == 0 else args.max_depth,
        n_jobs=args.n_jobs,
    )

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    df = read_wine_csv(cfg.data_path)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    df = df.dropna()

    if cfg.target_col not in df.columns:
        raise ValueError(f"Target '{cfg.target_col}' not found. Columns: {list(df.columns)}")

    X = df.drop(columns=[cfg.target_col])
    y = df[cfg.target_col]

    if cfg.task == "classification":
        y = y.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y if cfg.task == "classification" else None,
    )

    pipe = build_pipeline(cfg.task, cfg.n_estimators, cfg.max_depth, cfg.n_jobs)

    with mlflow.start_run(run_name=args.run_name or None):
        mlflow.log_params(asdict(cfg))
        mlflow.log_param("rows", int(df.shape[0]))
        mlflow.log_param("features", int(X.shape[1]))

        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        metrics = (
            evaluate_classification(y_test, y_pred)
            if cfg.task == "classification"
            else evaluate_regression(y_test, y_pred)
        )

        if cfg.task == "classification":
            mlflow.log_metric("accuracy", metrics["accuracy"])
            mlflow.log_dict(metrics["classification_report"], "classification_report.json")
            mlflow.log_dict(
                {"confusion_matrix": metrics["confusion_matrix"]}, "confusion_matrix.json"
            )
        else:
            mlflow.log_metrics({k: metrics[k] for k in ("mae", "rmse", "r2")})

        os.makedirs("artifacts", exist_ok=True)
        joblib.dump(pipe, "artifacts/model.joblib")

        out = {
            "config": asdict(cfg),
            "rows": int(df.shape[0]),
            "features": int(X.shape[1]),
            "metrics": metrics,
        }
        with open("artifacts/metrics.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

        mlflow.log_artifact("artifacts/metrics.json")
        mlflow.sklearn.log_model(pipe, "model")

    print("\n?. Training complete!")
    print("Model saved to: artifacts/model.joblib")
    print("Metrics saved to: artifacts/metrics.json")
    print("\n--- Accuracy ---" if cfg.task == "classification" else "\n--- Regression Metrics ---")
    print(json.dumps(metrics if cfg.task == "regression" else {"accuracy": metrics["accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
