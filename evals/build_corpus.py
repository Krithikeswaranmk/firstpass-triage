"""GitBugs (CC BY 4.0) -> data/work/corpus.jsonl and data/retrieval_{dev,test}.json.

A query is the *newer* issue of a duplicate pair; its gold answers are every older issue in the
same duplicate cluster. Search may only see issues created before the query, as it would live.
Clusters, not pairs, are split into dev and test, so no bug appears on both sides.
"""
from __future__ import annotations

import ast
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(10**9)
ROOT = Path(__file__).resolve().parents[1]


def main(bugs_csv: str, dup_csv: str):
    issues = {}
    for r in csv.DictReader(open(bugs_csv, encoding="utf-8", errors="replace")):
        n = int(r["Issue id"].strip())
        issues[n] = {"id": n, "title": r["Summary"].strip(), "body": r["Description"] or "",
                     "created": r["Created"], "closed": r["Resolved"], "resolution": r["Resolution"]}
    parent: dict[int, int] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in csv.DictReader(open(dup_csv)):
        a = re.sub(r"\D", "", r["Issue id"])
        for b in ast.literal_eval(r["Duplicates"]):
            b = re.sub(r"\D", "", b)
            if a and b:
                parent[find(int(a))] = find(int(b))
    clusters = defaultdict(list)
    for n in issues:
        if n in parent:
            clusters[find(n)].append(n)
    groups = [sorted(c, key=lambda n: issues[n]["created"]) for c in clusters.values() if len(c) > 1]
    groups.sort()
    random.Random(7).shuffle(groups)
    cut = len(groups) // 2
    for name, part in (("dev", groups[:cut]), ("test", groups[cut:])):
        # At most 2 queries per cluster so one famous bug cannot dominate the score.
        qs = [{"query": q, "gold": c[: c.index(q)]} for c in part for q in c[1:][:2]]
        (ROOT / f"data/retrieval_{name}.json").write_text(json.dumps(qs, indent=0) + "\n")
        print(name, len(part), "clusters", len(qs), "queries")
    out = ROOT / "data/work/corpus.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for n in sorted(issues):
            f.write(json.dumps(issues[n]) + "\n")
    print("corpus", len(issues), "largest cluster", max(map(len, groups)))


if __name__ == "__main__":
    main(*sys.argv[1:])
