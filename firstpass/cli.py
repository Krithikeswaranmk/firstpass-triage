"""firstpass triage <issue-url> | action | post"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .agent import Triage, triage
from .github import GitHub, parse_issue_url
from .llm import LLM
from .store import Store


def sync(gh: GitHub, repo: str, store: Store, limit: int) -> int:
    """First run reads the newest `limit` issues. Later runs read only what changed."""
    since = store.meta("synced")
    batch = gh.recent(repo, limit, since)
    store.upsert(batch)
    if batch:
        store.meta("synced", max(b["updated"] for b in batch))
    return len(batch)


def run(repo: str, number: int, db: str, limit: int) -> tuple[dict, Triage, Store]:
    gh, store = GitHub(), Store(db)
    sync(gh, repo, store, limit)
    issue = gh.issue(repo, number)
    ocr = ""
    try:
        from .ocr import read_issue_images

        ocr = read_issue_images(issue["body"])
    except ImportError:
        pass
    t = triage(issue, store, LLM(db=Path(db).with_name("llm.sqlite")), ocr)
    store.record(number, t.dict(), "drafted")
    return issue, t, store


def markdown(issue: dict, t: Triage) -> str:
    out = [f"## Firstpass: #{issue['id']} {issue['title']}", "", f"**{t.decision.replace('_', ' ')}**. {t.why}", ""]
    if t.matches:
        out += ["| Older issue | Verdict | Why |", "|---|---|---|"]
        out += [f"| #{m['id']} | {m['verdict']} | {m['reason'].replace('|', '/')} |" for m in t.matches]
        out.append("")
    if t.reply:
        out += ["### Draft reply", "", *(f"> {line}" for line in t.reply.splitlines()), "",
                f"Labels: {', '.join(t.labels)}", "", "Nothing has been posted. Approve the `post` job to send this."]
    return "\n".join(out + [f"\n_Warning: {w}_" for w in t.warnings]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="firstpass", description="First-pass triage for GitHub issues.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("triage", help="triage one issue and print the draft")
    a.add_argument("url")
    a.add_argument("--json", action="store_true")
    sub.add_parser("action", help="run inside GitHub Actions: draft only, never posts")
    sub.add_parser("post", help="run inside GitHub Actions after approval: post the draft")
    for p in sub.choices.values():
        p.add_argument("--db", default=".firstpass/store.sqlite")
        p.add_argument("--limit", type=int, default=int(os.environ.get("FIRSTPASS_LIMIT", 1000)))
        p.add_argument("--out", default="firstpass-draft.json")
    args = ap.parse_args(argv)

    if args.cmd == "triage":
        repo, n = parse_issue_url(args.url)
        issue, t, _ = run(repo, n, args.db, args.limit)
        print(json.dumps(t.dict(), indent=2) if args.json else markdown(issue, t))
        return 0

    repo = os.environ["GITHUB_REPOSITORY"]
    if args.cmd == "action":
        # The issue comes from the event file, not from shell interpolation, so its text cannot run as a command.
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        n = int((event.get("issue") or {}).get("number") or event["inputs"]["issue"])
        if str((event.get("inputs") or {}).get("reject")).lower() == "true":
            Store(args.db).reject(n)  # remembered, so the new draft below will not name the same original
        issue, t, _ = run(repo, n, args.db, args.limit)
        Path(args.out).write_text(json.dumps(t.dict()))
        for var, text in (("GITHUB_STEP_SUMMARY", markdown(issue, t)),
                          ("GITHUB_OUTPUT", f"has_reply={'true' if t.reply else 'false'}\n")):
            if os.environ.get(var):
                with open(os.environ[var], "a") as f:
                    f.write(text)
        return 0

    d = json.loads(Path(args.out).read_text())
    if not d["reply"]:
        print("Nothing to post.")
        return 0
    gh = GitHub()
    print(gh.comment(repo, int(d["issue"]), d["reply"]))
    gh.label(repo, int(d["issue"]), d["labels"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
