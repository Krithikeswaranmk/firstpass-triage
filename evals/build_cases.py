"""Pick the cases for the model eval: data/triage_cases.json.

The free Groq plan allows 100 requests a day per model, so the test split is under 100 cases.

  duplicate   a reviewed duplicate from the retrieval set. Right answer: name one of its originals.
  ready, needs_info, not_a_bug   random issues, labelled from their text.
  stripped    a clear issue with its steps, code and logs deleted. Real needs-info reports are rare in this
              dataset (8 of 200) because it only holds issues that maintainers had already accepted as bugs.
"""
import json
import random
import re

from evals.common import ROOT

# Chosen by reading what is left after stripping: only issues that really become unanswerable.
STRIPPED = {"dev": [198581, 134212, 78404, 67212, 143826, 119529],
            "test": [67609, 125606, 186765, 50102, 185970, 97294, 215430, 141510, 54088, 217907, 200189, 173749, 146890]}
SIZES = {"dev": {"duplicate": 22, "ready": 12, "not_a_bug_report": 5}, "test": {"duplicate": 40, "ready": 26, "not_a_bug_report": 8}}


def strip_steps(body: str) -> str:
    """Delete numbered and bulleted lines, code blocks and links; keep the version lines."""
    body = re.sub(r"<!--.*?-->|<details>.*?(?:</details>|\Z)|```.*?(?:```|\Z)", "", body, flags=re.DOTALL)
    keep = [ln for ln in body.splitlines()
            if not re.match(r"\s*(?:\d+[.)]|[-*])\s+\S", ln) or re.search(r"version|commit:|extensions", ln, re.IGNORECASE)]
    return re.sub(r"https?://\S+", "", "\n".join(keep))


def main():
    rng, cases = random.Random(11), []
    labels = json.loads((ROOT / "data/triage_labels.json").read_text())["issues"]
    for split, sizes in SIZES.items():
        qs = json.loads((ROOT / f"data/retrieval_{split}.json").read_text())
        dups = [q for q in qs if any(g["review"] == "same" for g in q["gold"])]
        for q in rng.sample(dups, sizes["duplicate"]):
            cases.append({"id": q["query"], "split": split, "kind": "duplicate", "expect": "duplicate",
                          "gold": [g["id"] for g in q["gold"] if g["review"] == "same"],
                          "unclear": [g["id"] for g in q["gold"] if g["review"] == "unclear"],
                          "hide_refs": [g["id"] for g in q["gold"]]})
        rows = [r for r in labels if r["split"] == split]
        for r in rows:
            if r["label"] == "needs_info":
                cases.append({"id": r["id"], "split": split, "kind": "needs_info", "expect": "needs_info"})
        for i in STRIPPED[split]:
            cases.append({"id": i, "split": split, "kind": "stripped", "expect": "needs_info"})
        for label in ("ready", "not_a_bug_report"):
            pool = [r["id"] for r in rows if r["label"] == label and r["id"] not in STRIPPED[split]]
            for i in rng.sample(pool, sizes[label]):
                cases.append({"id": i, "split": split, "kind": label, "expect": label.replace("_report", "")})
    (ROOT / "data/triage_cases.json").write_text(json.dumps(cases, indent=0) + "\n")
    for s in SIZES:
        print(s, sum(c["split"] == s for c in cases))


if __name__ == "__main__":
    main()
