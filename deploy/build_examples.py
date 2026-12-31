"""Save a few real issues and the 200 filed before each, so the demo has examples that need no GitHub call."""
import json
import sys

from evals.common import ROOT, load_corpus
from firstpass.store import Store
from firstpass.text import mask_refs

issues = load_corpus()
order = sorted(issues, key=lambda i: issues[i]["created"])
labels = {c["id"]: c.get("hide_refs", []) for c in json.loads((ROOT / "data/triage_cases.json").read_text())}
db = ROOT / "demo/microsoft__vscode.sqlite"
db.unlink(missing_ok=True)
store, out = Store(db), {}


def row(i: int) -> dict:
    r = issues[i]
    return {"id": i, "title": r["title"], "body": r["body"], "created": r["created"][:19].replace(" ", "T") + "Z",
            "state": "closed" if r["closed"] else "open", "reason": r["resolution"], "closed": r["closed"],
            "url": f"https://github.com/microsoft/vscode/issues/{i}"}


for i in map(int, sys.argv[1:]):
    before = [j for j in order[: order.index(i)]][-200:]
    store.upsert([row(j) for j in before])
    hide = set(labels.get(i, []))  # the link a maintainer added later would give the answer away
    out[f"microsoft/vscode#{i}"] = {**row(i), "title": mask_refs(issues[i]["title"], hide), "body": mask_refs(issues[i]["body"], hide)}
store.db.execute("vacuum")
(ROOT / "demo/examples.json").write_text(json.dumps(out, indent=1) + "\n")
print(store.count(), "issues", db.stat().st_size // 1024, "KB")
