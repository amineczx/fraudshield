import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
DATASET_SIZE = 100_000


def data_dir() -> Path:
    return Path(os.getenv("DATA_DIR", ROOT / "data"))


def model_dir() -> Path:
    return Path(os.getenv("MODEL_DIR", ROOT / "models"))
