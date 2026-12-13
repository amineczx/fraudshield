"""Load a trained model and score transactions one at a time."""

import json
import threading
from pathlib import Path

import pandas as pd
import xgboost as xgb

from ml.features import FEATURES, HistoryStore

REASON_COUNT = 3


def describe(feature: str, features: dict) -> str:
    """Human readable statement about one feature of a transaction."""
    value = features[feature]
    if feature in ("amount", "log_amount"):
        return f"amount of {features['amount']:.2f}"
    if feature == "amount_ratio":
        return f"amount is {value:.1f}x the client's average"
    if feature == "hour":
        return f"made at {int(value):02d}h UTC"
    if feature == "is_night":
        return "made at night" if value else "made during the day"
    if feature == "day_of_week":
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        return f"made on a {days[int(value)]}"
    if feature == "foreign_country":
        return "country differs from the usual one" if value else "usual country"
    if feature == "new_device":
        return "device never seen for this client" if value else "no new device"
    if feature in ("tx_count_10m", "tx_count_1h"):
        window = "10 minutes" if feature == "tx_count_10m" else "hour"
        return f"{int(value)} earlier transactions in the last {window}"
    if feature == "category_code":
        return "merchant category"
    return "high-risk category" if value else "low-risk category"


class FraudModel:
    def __init__(self, directory: Path):
        self.metadata = json.loads((directory / "metadata.json").read_text())
        if self.metadata["features"] != FEATURES:
            raise ValueError("the saved model uses other features: train it again")
        self.metrics = json.loads((directory / "metrics.json").read_text())
        self.threshold: float = self.metadata["threshold"]
        self.booster = xgb.Booster(model_file=directory / "model.json")
        # One row at a time: more threads only add contention and latency spikes
        self.booster.set_param({"nthread": 1})
        # Early stopping: only use the trees up to the best round.
        best = self.booster.attr("best_iteration")
        self._trees = (0, int(best) + 1) if best is not None else (0, 0)
        self.history = HistoryStore.from_profiles(
            json.loads((directory / "profiles.json").read_text())
        )
        self._lock = threading.Lock()

    def predict(self, tx: dict) -> dict:
        """Score a transaction and add it to the client's history."""
        with self._lock:
            features = self.history.process(tx)
        matrix = xgb.DMatrix(pd.DataFrame([features], columns=FEATURES), nthread=1)
        score = float(self.booster.predict(matrix, iteration_range=self._trees)[0])
        contributions = self.booster.predict(
            matrix, pred_contribs=True, iteration_range=self._trees
        )[0][:-1]  # the last value is the bias
        is_fraud = score >= self.threshold
        return {
            "score": score,
            "is_fraud": is_fraud,
            "decision": "fraud" if is_fraud else "legitimate",
            "threshold": self.threshold,
            "reasons": self._reasons(features, contributions, is_fraud),
        }

    @staticmethod
    def _reasons(features: dict, contributions, is_fraud: bool) -> list[dict]:
        """The features that pushed the most towards the decision (SHAP values)."""
        ranked = sorted(
            zip(FEATURES, (float(c) for c in contributions)),
            key=lambda item: item[1],
            reverse=is_fraud,
        )
        reasons: dict[str, dict] = {}
        for name, contribution in ranked:
            description = describe(name, features)
            # amount and log_amount say the same thing: keep the strongest only
            reasons.setdefault(
                description,
                {
                    "feature": name,
                    "value": float(features[name]),
                    "contribution": round(contribution, 4),
                    "description": description,
                },
            )
        return list(reasons.values())[:REASON_COUNT]
