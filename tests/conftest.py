import pytest
from fastapi.testclient import TestClient

from app import database
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API client backed by a throwaway SQLite database."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    database.get_engine.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    database.get_engine().dispose()
    database.get_engine.cache_clear()
