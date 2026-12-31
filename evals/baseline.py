"""Duplicate calls without a language model: name the top search hit when it is similar enough.

The similarity cut-off is chosen on the tuning cases and then applied unchanged to the test cases, so
this shows what the model adds over search alone. `python -m evals.baseline`
"""
from __future__ import annotations

import json

import numpy as np

from evals.build_cases import strip_steps
from evals.common import ROOT, doc_text, load_corpus, vectors
from evals.metrics import bootstrap_ci, mean
from firstpass.embed import Embedder
from firstpass.index import HybridIndex, to_day
from firstpass.text import clean, mask_refs


def top_hits(cases: list[dict]) -> list[tuple[dict, str, float]]:
    issues = load_corpus()
    ids, vec = list(issues), vectors(issues, "full")
    pos = {i: n for n, i in enumerate(ids)}
    created = np.array([r["created"] for r in issues.values()])
    days = np.array([to_day(r["created"]) for r in issues.values()])
    ix = HybridIndex(ids, [r["title"] for r in issues.values()], [r["text"] for r in issues.values()], vec)
    emb, out = Embedder(), []
    for c in cases:
        r, hide = issues[c["id"]], set(c.get("hide_refs", []))
        body = mask_refs(strip_steps(r["body"]) if c["kind"] == "stripped" else r["body"], hide)
        title = mask_refs(r["title"], hide)
        text = clean(body).text
        q = emb([doc_text({"title": title, "text": text, "body": body}, "full")])[0]
        top = ix.search(title, text, q, 1, created < r["created"], age_days=to_day(r["created"]) - days)[0][0]
        out.append((c, top, float(vec[pos[top]] @ q)))
    return out


def accepted() -> set[tuple[int, int]]:
    """The same extra pairs the agent gets credit for, so the two can be compared."""
    path = ROOT / "data/found_duplicates.json"
    return {tuple(p) for p in json.loads(path.read_text())["same"]} if path.exists() else set()


def score(hits: list[tuple[dict, str, float]], cut: float, extra: frozenset | set = frozenset()) -> dict:
    dup = [h for h in hits if h[0]["expect"] == "duplicate"]
    named = [h for h in hits if h[2] >= cut]
    good = [h for h in named if h[1] in h[0].get("gold", []) or (h[0]["id"], h[1]) in extra]
    found = [float(h in good) for h in dup]
    p, r = (len(good) / len(named) if named else 0.0), mean(found)
    return {"cases": len(dup), "found": int(sum(found)), "recall": round(r, 3), "recall_ci95": [round(x, 3) for x in bootstrap_ci(found)],
            "named": len(named), "named_right": len(good), "precision": round(p, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def main():
    cases = json.loads((ROOT / "data/triage_cases.json").read_text())
    dev, test = (top_hits([c for c in cases if c["split"] == s]) for s in ("dev", "test"))
    cut = max(sorted({h[2] for h in dev}), key=lambda x: score(dev, x)["f1"])
    out = {"rule": "top search hit, if cosine similarity >= cut", "cut": round(cut, 3), "dev": score(dev, cut), "test": score(test, cut),
           "dev_with_accepted_pairs": score(dev, cut, accepted())}
    (ROOT / "reports/baseline_no_model.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
