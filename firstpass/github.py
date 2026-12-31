"""The few GitHub REST calls Firstpass needs."""
from __future__ import annotations

import os
import re

import httpx

_LINK = re.compile(r"^(?:https?://)?github\.com/([\w.-]+)/([\w.-]+)/issues/(\d+)")


def parse_issue_url(url: str) -> tuple[str, int]:
    m = _LINK.match(url.strip())
    if not m:
        raise ValueError("Paste a link like https://github.com/owner/repo/issues/123")
    return f"{m[1]}/{m[2]}", int(m[3])


class GitHub:
    def __init__(self, token: str | None = None, transport: httpx.BaseTransport | None = None):
        token = token or os.environ.get("GITHUB_TOKEN")
        head = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "firstpass"}
        if token:
            head["Authorization"] = f"Bearer {token}"
        self.http = httpx.Client(base_url="https://api.github.com", headers=head, timeout=30, transport=transport)

    def _get(self, path: str, **params):
        r = self.http.get(path, params=params)
        if r.status_code == 404:
            raise LookupError("GitHub has no such public repository or issue.")
        if r.status_code in (403, 429) and r.headers.get("x-ratelimit-remaining") == "0":
            raise RuntimeError("GitHub's request limit is used up. Please try again later.")
        r.raise_for_status()
        return r.json()

    def issue(self, repo: str, n: int) -> dict:
        raw = self._get(f"/repos/{repo}/issues/{n}")
        if "pull_request" in raw:
            raise ValueError("That link is a pull request, not an issue.")
        return shape(raw)

    def recent(self, repo: str, limit: int, since: str | None = None) -> list[dict]:
        """Newest issues first, open and closed, pull requests skipped."""
        out: list[dict] = []
        for page in range(1, 60):
            kw = {"since": since, "sort": "updated"} if since else {}
            batch = self._get(f"/repos/{repo}/issues", state="all", per_page=100, page=page, **kw)
            out += [shape(r) for r in batch if "pull_request" not in r]
            if len(batch) < 100 or len(out) >= limit:
                break
        return out[:limit]

    def before(self, repo: str, created: str, limit: int) -> list[dict]:
        """The issues filed just before a moment, newest first. An old issue needs the ones from its own time."""
        out: list[dict] = []
        for page in range(1, limit // 100 + 2):
            q = f"repo:{repo} is:issue created:<{created}"
            batch = self._get("/search/issues", q=q, sort="created", order="desc", per_page=min(100, limit), page=page)["items"]
            out += [shape(r) for r in batch]
            if len(batch) < 100 or len(out) >= limit:
                break
        return out[:limit]

    def comment(self, repo: str, n: int, body: str) -> str:
        r = self.http.post(f"/repos/{repo}/issues/{n}/comments", json={"body": body})
        r.raise_for_status()
        return r.json()["html_url"]

    def label(self, repo: str, n: int, labels: list[str]) -> None:
        self.http.post(f"/repos/{repo}/issues/{n}/labels", json={"labels": labels}).raise_for_status()


def shape(r: dict) -> dict:
    return {"id": r["number"], "title": r["title"], "body": r.get("body") or "", "state": r["state"],
            "reason": r.get("state_reason"), "created": r["created_at"], "closed": r.get("closed_at"),
            "updated": r["updated_at"], "url": r["html_url"], "author": (r.get("user") or {}).get("login")}
