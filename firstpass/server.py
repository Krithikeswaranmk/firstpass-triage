"""The public demo: paste an issue link, see the evidence and the draft. It cannot post to GitHub."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import triage
from .cli import sync
from .github import GitHub, parse_issue_url
from .llm import LLM, LLMError, QuotaExhausted
from .store import Store

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FIRSTPASS_DATA", ROOT / ".firstpass"))
LIMIT = int(os.environ.get("FIRSTPASS_DEMO_ISSUES", 400))
PER_HOUR = int(os.environ.get("FIRSTPASS_PER_HOUR", 8))
RESYNC = 900

app = FastAPI(title="Firstpass", docs_url=None, redoc_url=None)
_stores: dict[str, tuple[Store, threading.Lock]] = {}
_guard = threading.Lock()
_seen: dict[str, deque] = defaultdict(deque)


class Ask(BaseModel):
    url: str = Field(max_length=300)


def _allow(ip: str) -> None:
    now, q = time.time(), _seen[ip]
    while q and q[0] < now - 3600:
        q.popleft()
    if len(q) >= PER_HOUR:
        raise HTTPException(429, f"The demo allows {PER_HOUR} issues an hour per visitor. Please try again later.")
    q.append(now)


def _store(repo: str) -> tuple[Store, threading.Lock]:
    with _guard:
        if repo not in _stores:
            _stores[repo] = (Store(DATA / (repo.replace("/", "__") + ".sqlite")), threading.Lock())
        return _stores[repo]


@app.post("/api/triage")
def api_triage(ask: Ask, request: Request) -> dict:
    try:
        repo, number = parse_issue_url(ask.url)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    _allow(request.client.host if request.client else "?")
    try:
        gh = GitHub()
        issue = gh.issue(repo, number)
        store, lock = _store(repo.lower())
        with lock:
            if time.time() - float(store.meta("checked") or 0) > RESYNC:
                sync(gh, repo, store, LIMIT)
                store.meta("checked", str(time.time()))
            ocr = ""
            try:
                from .ocr import read_issue_images

                ocr = read_issue_images(issue["body"])
            except ImportError:
                pass
            t = triage(issue, store, LLM(db=DATA / "llm.sqlite"), ocr, max_wait=20)
            older = {i: store.get(i) for i in t.candidates}
            size = store.count()
    except (ValueError, LookupError) as e:
        raise HTTPException(404, str(e)) from e
    except QuotaExhausted as e:
        raise HTTPException(503, "Today's free model quota is used up. It resets within 24 hours.") from e
    except (LLMError, RuntimeError) as e:
        raise HTTPException(503, str(e)[:200]) from e
    except httpx.HTTPError as e:
        raise HTTPException(502, "GitHub did not answer. Please try again.") from e
    return {**t.dict(), "title": issue["title"], "url": issue["url"], "repo": repo, "searched": size, "read_from_images": ocr,
            "older": [{k: d[k] for k in ("id", "title", "state", "url")} for d in older.values() if d]}


@app.get("/api/results")
def api_results() -> dict:
    """Whatever the eval scripts last wrote to reports/. Nothing here is typed in by hand."""
    out = {}
    for p in sorted((ROOT / "reports").glob("*.json")):
        d = json.loads(p.read_text())
        d.pop("rows", None)
        out[p.stem] = d
    return out


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(ROOT / "web/index.html")


@app.get("/results")
def results() -> FileResponse:
    return FileResponse(ROOT / "web/results.html")
