import pytest
from fastapi.testclient import TestClient

from app import llm
from app.assistant import daily_cap
from app.main import _hits, app


@pytest.fixture(autouse=True)
def _no_real_llm(monkeypatch):
    """Tests never reach Groq or AWS: no key unless a test provides a fake completion."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    llm.api_key.cache_clear()
    monkeypatch.setattr(llm.settings, "GROQ_API_KEY_PARAMETER", "")
    daily_cap._day = ""
    yield
    llm.api_key.cache_clear()


@pytest.fixture
def client() -> TestClient:
    _hits.clear()
    return TestClient(app)
