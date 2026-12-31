import pytest
from fastapi.testclient import TestClient

from firstpass import server


@pytest.fixture
def web():
    server._seen.clear()
    return TestClient(server.app)


def test_pages_load(web):
    assert "Firstpass" in web.get("/").text
    assert web.get("/results").status_code == 200
    assert isinstance(web.get("/api/results").json(), dict)


def test_bad_link_is_explained_and_not_counted(web):
    for _ in range(server.PER_HOUR + 3):
        r = web.post("/api/triage", json={"url": "https://example.com"})
        assert r.status_code == 400 and "github.com" in r.json()["detail"]


def test_hourly_limit(web, monkeypatch):
    monkeypatch.setattr(server.GitHub, "issue", lambda *a: (_ for _ in ()).throw(LookupError("no such issue")))
    codes = [web.post("/api/triage", json={"url": "https://github.com/a/b/issues/1"}).status_code for _ in range(server.PER_HOUR + 1)]
    assert codes == [404] * server.PER_HOUR + [429]
