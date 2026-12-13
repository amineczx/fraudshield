import pytest
from fastapi.testclient import TestClient

from app import database
from app.main import app
from ml.train import train


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """A model trained once on the full dataset: (directory, test metrics)."""
    directory = tmp_path_factory.mktemp("models")
    metrics = train(out=directory, data=tmp_path_factory.mktemp("data"))
    return directory, metrics


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API client backed by a throwaway SQLite database, without a model."""
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "no-model"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    database.get_engine.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    database.get_engine().dispose()
    database.get_engine.cache_clear()


@pytest.fixture
def model_client(client, trained, monkeypatch):
    """The same API, restarted with a trained model."""
    monkeypatch.setenv("MODEL_DIR", str(trained[0]))
    with TestClient(app) as test_client:
        yield test_client
