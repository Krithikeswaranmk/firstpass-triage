import json

import httpx

from firstpass import cli
from firstpass.agent import Triage


def test_action_drafts_without_posting_and_post_sends_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"inputs": {"issue": "5", "reject": "false"}}))
    for k, v in {"GITHUB_REPOSITORY": "a/b", "GITHUB_EVENT_PATH": str(event), "GITHUB_OUTPUT": str(tmp_path / "out"),
                 "GITHUB_STEP_SUMMARY": str(tmp_path / "sum")}.items():
        monkeypatch.setenv(k, v)
    t = Triage(5, "needs_info", "Missing: how to trigger it.", reply="Thanks. Which shell?", labels=["needs-info"])
    monkeypatch.setattr(cli, "run", lambda *a: ({"id": 5, "title": "T"}, t, None))
    sent = []

    def handler(r):
        sent.append((r.method, r.url.path))
        return httpx.Response(201, json={"html_url": "https://github.com/a/b/issues/5#c"})

    real = cli.GitHub
    monkeypatch.setattr(cli, "GitHub", lambda: real("t", httpx.MockTransport(handler)))
    assert cli.main(["action"]) == 0
    assert sent == [] and "has_reply=true" in (tmp_path / "out").read_text()
    assert "Nothing has been posted" in (tmp_path / "sum").read_text()
    cli.main(["post"])
    assert sent == [("POST", "/repos/a/b/issues/5/comments"), ("POST", "/repos/a/b/issues/5/labels")]
