"""Pick the issues for the triage test set: 200 random issues with no image or video attached.

Issues that depend on a screenshot are left out because the dataset has no images, so nobody could
label them fairly from the text. Issues used as retrieval queries are left out too.
"""
import json
import random

from evals.common import ROOT, load_corpus
from firstpass.text import clean


def main():
    issues = load_corpus()
    used = {q["query"] for s in ("dev", "test") for q in json.loads((ROOT / f"data/retrieval_{s}.json").read_text())}
    pool = []
    for r in issues.values():
        c = clean(r["body"])
        if r["id"] not in used and not c.images and not c.has_video and r["created"] >= "2018":
            pool.append(r["id"])
    ids = random.Random(20).sample(pool, 200)
    (ROOT / "data/work/triage_ids.json").write_text(json.dumps({"dev": ids[:80], "test": ids[80:]}) + "\n")
    print(len(pool), "eligible")


if __name__ == "__main__":
    main()
