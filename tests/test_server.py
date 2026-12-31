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


def test_example_answers_without_github_and_is_kept(web, monkeypatch, tmp_path):
    import json

    import httpx

    from firstpass.llm import LLM as Real
    from firstpass.llm import Provider

    calls = []

    def reply(_):
        calls.append(1)
        seen = {"summary": "s", "kind": "bug", "what_happens": True, "how_to_trigger": True, "evidence": None,
                "questions": [], "matches": []}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(seen)}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    monkeypatch.setenv("K", "x")
    monkeypatch.setattr(server, "DATA", tmp_path)
    monkeypatch.setattr(server, "_stores", {})
    monkeypatch.setattr(server, "_answers", {})
    monkeypatch.setattr(server.GitHub, "_get", lambda *a, **k: pytest.fail("called GitHub"))
    monkeypatch.setattr(server, "LLM", lambda db: Real([Provider("groq", "m", "K", "https://x.test")], db, httpx.MockTransport(reply)))
    url = web.get("/api/examples").json()[0]["url"]
    first = web.post("/api/triage", json={"url": url})
    assert first.status_code == 200 and first.json()["searched"] > 100 and len(first.json()["older"]) == 12
    assert web.post("/api/triage", json={"url": url}).json() == first.json() and len(calls) == 1


def test_older_issue_reads_the_issues_filed_before_it():
    import httpx

    asked = []

    def reply(r):
        asked.append(r.url.params["q"])
        return httpx.Response(200, json={"items": []})

    server.GitHub(transport=httpx.MockTransport(reply)).before("a/b", "2020-01-02T03:04:05Z", 200)
    assert asked == ["repo:a/b is:issue created:<2020-01-02T03:04:05Z"]
