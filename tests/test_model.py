from ml.dataset import build_dataset
from ml.train import is_trained


def test_dataset_is_reproducible_and_chronological():
    first = build_dataset(2000, seed=1)
    assert first.equals(build_dataset(2000, seed=1))
    assert first["timestamp"].map(str).is_monotonic_increasing


def test_model_quality_on_the_test_set(trained):
    directory, metrics = trained
    assert is_trained(directory)
    assert metrics["xgboost"]["roc_auc"] >= 0.85
    assert metrics["xgboost"]["f1"] > metrics["logistic_regression"]["f1"]
