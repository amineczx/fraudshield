"""Train the fraud model and the logistic regression baseline."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.config import DATASET_SIZE, SEED, data_dir, model_dir
from ml.dataset import build_dataset
from ml.features import FEATURES, HistoryStore


def build_features(transactions: pd.DataFrame) -> tuple[pd.DataFrame, HistoryStore]:
    """Replay the transactions in order, exactly as they would arrive live."""
    store = HistoryStore()
    rows = [store.process(tx) for tx in transactions.to_dict("records")]
    return pd.DataFrame(rows, columns=FEATURES), store


def split(features: pd.DataFrame, labels: pd.Series, seed: int = SEED):
    """Stratified 64 % train, 16 % validation, 20 % test."""
    x_rest, x_test, y_rest, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=seed
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_rest, y_rest, test_size=0.2, stratify=y_rest, random_state=seed
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def best_f1_threshold(labels, scores) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def measure(labels, scores, threshold: float) -> dict:
    predicted = scores >= threshold
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted)),
        "f1": float(f1_score(labels, predicted)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        # [[true negatives, false positives], [false negatives, true positives]]
        "confusion_matrix": confusion_matrix(labels, predicted).tolist(),
    }


def train(
    size: int = DATASET_SIZE, seed: int = SEED, out: Path | None = None, data: Path | None = None
) -> dict:
    """Train both models, save them in `out` and return the test metrics."""
    out = out or model_dir()
    data = data or data_dir()
    out.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)

    transactions = build_dataset(size, seed)
    transactions.to_csv(data / "transactions.csv", index=False)
    features, store = build_features(transactions)
    labels = transactions["is_fraud"].astype(int)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split(features, labels, seed)

    model = XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum()),
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=seed,
    )
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)

    baseline = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    baseline.fit(x_train, y_train)

    thresholds, metrics = {}, {}
    for name, estimator in (("xgboost", model), ("logistic_regression", baseline)):
        thresholds[name] = best_f1_threshold(y_val, estimator.predict_proba(x_val)[:, 1])
        scores = estimator.predict_proba(x_test)[:, 1]
        metrics[name] = measure(y_test, scores, thresholds[name])

    trained_at = datetime.now(timezone.utc)
    metadata = {
        "version": trained_at.strftime("%Y%m%d-%H%M%S"),
        "trained_at": trained_at.isoformat(),
        "threshold": thresholds["xgboost"],
        "baseline_threshold": thresholds["logistic_regression"],
        "features": FEATURES,
        "dataset": {"size": size, "seed": seed, "fraud_rate": float(labels.mean())},
    }
    model.save_model(out / "model.json")
    joblib.dump(baseline, out / "baseline.joblib")
    (out / "profiles.json").write_text(json.dumps(store.to_profiles()))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # Written last: its presence means the model directory is complete.
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metrics


def is_trained(directory: Path) -> bool:
    """True if a model matching the current features is saved in `directory`."""
    path = directory / "metadata.json"
    return path.exists() and json.loads(path.read_text())["features"] == FEATURES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--if-missing", action="store_true", help="keep an existing model")
    args = parser.parse_args()
    if args.if_missing and is_trained(model_dir()):
        print(f"model already present in {model_dir()}")
        return
    for name, values in train().items():
        print(name, " ".join(f"{k}={v:.3f}" for k, v in values.items() if k != "confusion_matrix"))
    print(f"model saved in {model_dir()}")


if __name__ == "__main__":
    main()
