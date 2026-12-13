"""Evaluate the saved models on the test set and draw the charts."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, roc_curve

from ml.config import ROOT, model_dir
from ml.dataset import build_dataset
from ml.features import FEATURES
from ml.train import build_features, measure, split

OUTPUT = ROOT / "docs" / "ml"
NAMES = {"xgboost": "XGBoost", "logistic_regression": "Logistic regression"}
COLORS = {"xgboost": "#2a78d6", "logistic_regression": "#eb6834"}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eaf2fc", "#2a78d6", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "grid.color": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "legend.frameon": False, "figure.dpi": 150, "lines.linewidth": 2,
})


def save(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(OUTPUT / name)
    plt.close(figure)


def curve_chart(name: str, title: str, x_label: str, y_label: str, curves: dict) -> None:
    figure, axes = plt.subplots(figsize=(6, 4.5))
    for model, (x, y, score) in curves.items():
        axes.plot(x, y, color=COLORS[model], label=f"{NAMES[model]} ({score:.3f})")
    axes.set(title=title, xlabel=x_label, ylabel=y_label, xlim=(-0.01, 1.01), ylim=(0, 1.02))
    axes.grid(True, linewidth=0.8)
    axes.legend(loc="lower right" if name == "roc_curve.png" else "lower left")
    save(figure, name)


def confusion_chart(matrices: dict) -> None:
    figure, all_axes = plt.subplots(1, len(matrices), figsize=(8, 3.8))
    for axes, (model, matrix) in zip(all_axes, matrices.items()):
        matrix = np.array(matrix)
        share = matrix / matrix.sum(axis=1, keepdims=True)
        axes.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for row in range(2):
            for column in range(2):
                axes.text(
                    column, row, f"{matrix[row, column]:,}\n{share[row, column]:.1%}",
                    ha="center", va="center",
                    color="white" if share[row, column] > 0.5 else INK,
                )
        axes.set(title=NAMES[model], xlabel="Predicted", ylabel="Actual")
        axes.set_xticks([0, 1], ["Legitimate", "Fraud"])
        axes.set_yticks([0, 1], ["Legitimate", "Fraud"])
        axes.tick_params(length=0)
    save(figure, "confusion_matrix.png")


def importance_chart(model: xgb.XGBClassifier, features) -> None:
    contributions = model.get_booster().predict(xgb.DMatrix(features), pred_contribs=True)
    importance = np.abs(contributions[:, :-1]).mean(axis=0)  # last column is the bias
    order = np.argsort(importance)
    figure, axes = plt.subplots(figsize=(6.5, 4.5))
    axes.barh([FEATURES[i] for i in order], importance[order], color=COLORS["xgboost"], height=0.6)
    axes.set(title="XGBoost feature importance", xlabel="Mean |SHAP value| on the test set")
    axes.grid(True, axis="x", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(axis="y", length=0)
    save(figure, "feature_importance.png")


def evaluate(directory: Path | None = None) -> dict:
    directory = directory or model_dir()
    metadata = json.loads((directory / "metadata.json").read_text())
    dataset = metadata["dataset"]
    transactions = build_dataset(dataset["size"], dataset["seed"])
    features, _ = build_features(transactions)
    labels = transactions["is_fraud"].astype(int)
    _, _, (x_test, y_test) = split(features, labels, dataset["seed"])

    model = xgb.XGBClassifier()
    model.load_model(directory / "model.json")
    estimators = {
        "xgboost": (model, metadata["threshold"]),
        "logistic_regression": (
            joblib.load(directory / "baseline.joblib"), metadata["baseline_threshold"],
        ),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics, roc, precision_recall = {}, {}, {}
    for name, (estimator, threshold) in estimators.items():
        scores = estimator.predict_proba(x_test)[:, 1]
        metrics[name] = measure(y_test, scores, threshold)
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, scores)
        roc[name] = (false_positive_rate, true_positive_rate, metrics[name]["roc_auc"])
        precision, recall, _ = precision_recall_curve(y_test, scores)
        precision_recall[name] = (recall, precision, metrics[name]["pr_auc"])

    curve_chart("roc_curve.png", "ROC curve (AUC)", "False positive rate",
                "True positive rate", roc)
    curve_chart("precision_recall_curve.png", "Precision-recall curve (PR AUC)", "Recall",
                "Precision", precision_recall)
    confusion_chart({name: values["confusion_matrix"] for name, values in metrics.items()})
    importance_chart(model, x_test)
    return metrics


def main() -> None:
    metrics = evaluate()
    columns = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    print(f"{'model':<20}" + "".join(f"{c:>10}" for c in columns) + "  TN/FP/FN/TP")
    for name, values in metrics.items():
        (tn, fp), (fn, tp) = values["confusion_matrix"]
        print(f"{NAMES[name]:<20}" + "".join(f"{values[c]:>10.3f}" for c in columns)
              + f"  {tn}/{fp}/{fn}/{tp}")
    print(f"charts saved in {OUTPUT}")


if __name__ == "__main__":
    main()
