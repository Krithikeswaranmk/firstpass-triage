"""The context store: what Firstpass remembers about one repository, in one SQLite file.

  issues    title, cleaned text, state, version, and a vector. Re-embedded only when the text changes.
  verdicts  every draft and what the maintainer did with it.
  not_dup   pairs a maintainer said are different. Never proposed again.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from .index import HybridIndex, to_day
from .text import clean


class Store:
    def __init__(self, path: str | Path = ":memory:", embedder=None):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            create table if not exists issues(id integer primary key, title text, text text, state text, reason text,
                created text, closed text, updated text, url text, digest text, vec blob);
            create table if not exists verdicts(issue integer, at real, draft text, status text, note text);
            create table if not exists not_dup(a integer, b integer, primary key(a, b));
            create table if not exists meta(k text primary key, v text);
        """)
        self._embed = embedder
        self._index: HybridIndex | None = None

    @property
    def embed(self):
        if self._embed is None:
            from .embed import Embedder

            self._embed = Embedder()
        return self._embed

    def upsert(self, issues: list[dict]) -> int:
        """Add or refresh issues. Returns how many needed a new embedding."""
        fresh = []
        for r in issues:
            text = clean(r.get("body")).text
            digest = hashlib.sha1((r["title"] + "\0" + text).encode()).hexdigest()
            old = self.db.execute("select digest from issues where id=?", (r["id"],)).fetchone()
            row = (r["title"], text, r.get("state", "open"), r.get("reason"), r.get("created", ""), r.get("closed"),
                   r.get("updated"), r.get("url"), digest)
            if old and old["digest"] == digest:
                self.db.execute("update issues set title=?,text=?,state=?,reason=?,created=?,closed=?,updated=?,url=?,"
                                "digest=? where id=?", (*row, r["id"]))
            else:
                fresh.append((r["id"], row))
        if fresh:
            vecs = self.embed([row[0] + "\n" + row[1] for _, row in fresh])
            self.db.executemany("insert or replace into issues values(?,?,?,?,?,?,?,?,?,?,?)",
                                [(i, *row, v.astype(np.float32).tobytes())
                                 for (i, row), v in zip(fresh, vecs, strict=True)])
        self.db.commit()
        if issues:
            self._index = None
        return len(fresh)

    def index(self) -> HybridIndex:
        if self._index is None:
            rows = self.db.execute("select id,title,text,created,vec from issues order by id").fetchall()
            vec = np.array([np.frombuffer(r["vec"], np.float32) for r in rows]) if rows else np.zeros((0, 384), np.float32)
            self._days = np.array([to_day(r["created"]) if r["created"] else np.nan for r in rows])
            self._index = HybridIndex([r["id"] for r in rows], [r["title"] for r in rows], [r["text"] for r in rows], vec)
        return self._index

    def get(self, issue: int) -> dict | None:
        r = self.db.execute("select id,title,text,state,reason,created,closed,url from issues where id=?", (issue,)).fetchone()
        return dict(r) if r else None

    def candidates(self, issue: dict, k: int) -> list[dict]:
        """Issues that look like this one and are older, minus itself and minus pairs a maintainer rejected."""
        if not self.count():
            return []
        text = clean(issue.get("body")).text
        blocked = {issue["id"]} | {r["b"] for r in self.db.execute("select b from not_dup where a=?", (issue["id"],))}
        ix = self.index()
        allowed = np.array([int(i) < issue["id"] and int(i) not in blocked for i in ix.ids])
        now = to_day(issue["created"]) if issue.get("created") else np.nan
        ages = np.nan_to_num(now - self._days)  # unknown dates are not discounted
        hits = ix.search(issue["title"], text, self.embed([issue["title"] + "\n" + text])[0], k, allowed, age_days=ages)
        return [{**self.get(i), "score": s} for i, s in hits]

    def count(self) -> int:
        return self.db.execute("select count(*) from issues").fetchone()[0]

    def record(self, issue: int, draft: dict, status: str, note: str = "") -> None:
        self.db.execute("insert into verdicts values(?,?,?,?,?)", (issue, time.time(), json.dumps(draft), status, note))
        if status == "rejected" and draft.get("decision") == "duplicate" and draft.get("duplicate_of"):
            self.db.execute("insert or ignore into not_dup values(?,?)", (issue, draft["duplicate_of"]))
        self.db.commit()

    def reject(self, issue: int) -> dict | None:
        """The maintainer says the last draft for this issue was wrong. Returns that draft."""
        r = self.db.execute("select draft from verdicts where issue=? and status='drafted' order by at desc", (issue,)).fetchone()
        if not r:
            return None
        self.record(issue, json.loads(r["draft"]), "rejected")
        return json.loads(r["draft"])

    def approval(self) -> dict:
        rows = self.db.execute("select status, count(*) n from verdicts group by status").fetchall()
        return {r["status"]: r["n"] for r in rows}

    def meta(self, k: str, v: str | None = None) -> str | None:
        if v is not None:
            self.db.execute("insert or replace into meta values(?,?)", (k, v))
            self.db.commit()
            return v
        r = self.db.execute("select v from meta where k=?", (k,)).fetchone()
        return r["v"] if r else None
