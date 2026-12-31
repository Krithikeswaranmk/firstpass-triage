"""Offline duplicate-retrieval eval. No LLM. `python -m evals.retrieval dev reviewed`"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from evals.common import ROOT, doc_text, load_corpus, vectors
from evals.metrics import bootstrap_ci, hit, mean, ndcg, paired_ci, rr
from firstpass.embed import Embedder
from firstpass.index import HybridIndex, SearchConfig, to_day
from firstpass.text import mask_refs

OLD = {"dense_weight": 1.0, "rrf_k": 60, "pool": 200, "recency_days": None}  # settings before tuning
RUNS = {
    "bm25, raw body": ("raw", SearchConfig(**OLD, dense=False)),
    "bm25, cleaned": ("full", SearchConfig(**OLD, dense=False)),
    "vectors, title only": ("title", SearchConfig(**OLD, sparse=False)),
    "vectors, raw body": ("raw", SearchConfig(**OLD, sparse=False)),
    "vectors, cleaned": ("full", SearchConfig(**OLD, sparse=False)),
    "hybrid, raw body": ("raw", SearchConfig(**OLD)),
    "hybrid, cleaned": ("full", SearchConfig(**OLD)),
    "hybrid, cleaned, tuned fusion": ("full", SearchConfig(recency_days=None)),
    "bm25, cleaned, recency": ("full", SearchConfig(dense=False)),
    "vectors, cleaned, recency": ("full", SearchConfig(sparse=False)),
    "hybrid, cleaned, tuned fusion, recency (shipped)": ("full", SearchConfig()),
}


SHIPPED = list(RUNS)[-1]


def gold_ids(q: dict, labels: str) -> set[int]:
    """raw: the dataset's direct labels. reviewed: pairs whose text shows the same bug."""
    if labels == "raw":
        return {g["id"] for g in q["gold"] if g["link"] == "direct"}
    return {g["id"] for g in q["gold"] if g["review"] == "same"}


def main(split: str = "dev", labels: str = "reviewed", mode: str = "all"):
    issues = load_corpus()
    qs = json.loads((ROOT / f"data/retrieval_{split}.json").read_text())
    qs = [q for q in qs if gold_ids(q, labels)]
    created = np.array([r["created"] for r in issues.values()])
    days = np.array([to_day(r["created"]) for r in issues.values()])
    ids, emb = list(issues), Embedder()
    built, rows, per = {}, {}, {}
    for name, (kind, cfg) in RUNS.items():
        if mode == "check" and name != SHIPPED:
            continue
        if kind not in built:
            body = "body" if kind == "raw" else "text"
            built[kind] = HybridIndex(ids, [r["title"] for r in issues.values()],
                                      [r[body] if kind != "title" else "" for r in issues.values()],
                                      vectors(issues, kind))
        ix, res, t = built[kind], [], 0.0
        for q in qs:
            r, gold = issues[q["query"]], gold_ids(q, labels)
            hide = {g["id"] for g in q["gold"]}
            vec = emb([doc_text(r, kind, hide)])[0]
            body = {"raw": r["body"], "full": r["text"], "title": ""}[kind]
            s = time.perf_counter()
            hits = ix.search(mask_refs(r["title"], hide), mask_refs(body, hide), vec, 50, created < r["created"], cfg,
                             to_day(r["created"]) - days)
            t += time.perf_counter() - s
            ranked = [h[0] for h in hits]
            res.append({"query": q["query"], "rr": rr(ranked, gold), "ndcg@10": ndcg(ranked, gold),
                        **{f"hit@{k}": hit(ranked, gold, k) for k in (1, 5, 8, 12, 20, 50)}})
        per[name] = res
        rows[name] = {m: round(mean(x[m] for x in res), 3) for m in res[0] if m != "query"}
        rows[name]["mrr_ci95"] = [round(x, 3) for x in bootstrap_ci([x["rr"] for x in res])]
        rows[name]["search_ms"] = round(1000 * t / len(qs), 1)
        print(f"{name:50}", rows[name], flush=True)
    if mode == "check":  # the regression gate: compare with the saved report instead of replacing it
        saved = json.loads((ROOT / f"reports/retrieval_{split}_{labels}.json").read_text())["runs"][SHIPPED]
        drop = {m: (saved[m], rows[SHIPPED][m]) for m in ("rr", "hit@12") if rows[SHIPPED][m] < saved[m] - 0.02}
        if drop:
            raise SystemExit(f"Search got worse (saved, now): {drop}")
        print("No regression against the saved report.")
        return
    base = [x["rr"] for x in per["bm25, raw body"]]
    for n in per:
        rows[n]["mrr_gain_vs_raw_bm25"] = [round(x, 3) for x in paired_ci(base, [x["rr"] for x in per[n]])]
    out = json.dumps({"split": split, "labels": labels, "queries": len(qs), "runs": rows}, indent=1)
    (ROOT / f"reports/retrieval_{split}_{labels}.json").write_text(out + "\n")
    (ROOT / f"data/work/retrieval_{split}_{labels}_per_query.json").write_text(json.dumps(per))


if __name__ == "__main__":
    main(*sys.argv[1:])
