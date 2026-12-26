"""Shared pytest fixtures for Safe-Dose 3.0 backend tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.database import init_db  # noqa: E402
from app.engine.pipeline import SafeDoseEngine  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_safedose.db"
    init_db(db_path)
    return db_path


@pytest.fixture(scope="session")
def shared_engine() -> SafeDoseEngine:
    return SafeDoseEngine()


@pytest.fixture()
def client(temp_db: Path):
    app = create_app(db_path=temp_db)
    with TestClient(app) as c:
        yield c
