import pytest


@pytest.fixture(autouse=True)
def isolated_sessions_and_credentials(monkeypatch):
    from api.main import sessions

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    sessions.clear()
    yield
    sessions.clear()
