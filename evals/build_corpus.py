"""GitBugs (CC BY 4.0) -> data/work/corpus.jsonl and data/retrieval_{dev,test}.json.

A query is the *newer* issue of a duplicate pair; its gold answers are the older issues labelled as
duplicates of it. Search may only see issues created before the query, as it would live.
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


def main(bugs_csv: str, dup_csv: str, *flags: str):
    issues = {}
    for r in csv.DictReader(open(bugs_csv, encoding="utf-8", errors="replace")):
        n = int(r["Issue id"].strip())
        issues[n] = {"id": n, "title": r["Summary"].strip(), "body": r["Description"] or "",
                     "created": r["Created"], "closed": r["Resolved"], "resolution": r["Resolution"]}
    out = ROOT / "data/work/corpus.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for n in sorted(issues):
            f.write(json.dumps(issues[n]) + "\n")
    if "--corpus-only" in flags:  # keep the committed, reviewed query files as they are
        return

    # GitBugs lists, for each issue, the numbers its thread called duplicates. The lists were scraped, so
    # some entries are not issue numbers at all ('05321' and '935227' are pieces of commit hashes).
    newest = max(issues)
    links = defaultdict(set)
    for r in csv.DictReader(open(dup_csv)):
        a = int(re.sub(r"\D", "", r["Issue id"]))
        for b in ast.literal_eval(r["Duplicates"]):
            b = re.sub(r"\D", "", b)
            if b and b[0] != "0" and int(b) <= newest and int(b) != a:
                links[a].add(int(b))
                links[int(b)].add(a)

    # Two issues are a labelled pair if one names the other, or a third issue names both. Going further
    # (full transitive clusters) lets one bad link join unrelated bugs. Sibling pairs are noisier than
    # direct ones, so only direct pairs count as raw labels. See reports/label_audit.md.
    pairs = {}
    for a in issues:
        for b in links[a]:
            if b in issues:
                pairs[a, b] = "direct"
            for c in links[b]:
                if c in issues and c != a:
                    pairs.setdefault((a, c), "sibling")

    gold = defaultdict(list)
    for (a, b), kind in pairs.items():
        if issues[b]["created"] < issues[a]["created"]:
            gold[a].append({"id": b, "link": kind})

    # Split by connected component so related bugs never sit on both sides.
    comp, seen = [], set()
    for a in sorted(links):
        if a in seen:
            continue
        stack, members = [a], []
        seen.add(a)
        while stack:
            x = stack.pop()
            members.append(x)
            for y in links[x] - seen:
                seen.add(y)
                stack.append(y)
        queries = [m for m in members if any(g["link"] == "direct" for g in gold.get(m, []))]
        queries.sort(key=lambda n: issues[n]["created"])
        if queries:
            comp.append(queries)
    comp.sort()
    random.Random(7).shuffle(comp)
    cut = len(comp) // 2
    for name, part in (("dev", comp[:cut]), ("test", comp[cut:])):
        # At most 2 queries per component so one famous bug cannot dominate the score.
        qs = [{"query": q, "gold": sorted(gold[q], key=lambda g: g["id"])} for c in part for q in c[:2]]
        (ROOT / f"data/retrieval_{name}.json").write_text(json.dumps(qs, indent=0) + "\n")
        print(name, len(part), "components", len(qs), "queries", sum(len(q["gold"]) for q in qs), "pairs")
    print("corpus", len(issues))


if __name__ == "__main__":
    main(*sys.argv[1:])
