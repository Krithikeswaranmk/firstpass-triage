from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from firstpass.embed import Embedder
from firstpass.text import clean, mask_refs

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/work"


def load_corpus() -> dict[int, dict]:
    path = WORK / "corpus.jsonl"
    if not path.exists():
        raise SystemExit("No corpus. Run: python evals/build_corpus.py <vscode_bugs.csv> <vscode_bugs-combined.csv>")
    issues = {}
    for line in path.open():
        r = json.loads(line)
        r["text"] = clean(r["body"]).text
        issues[r["id"]] = r
    return issues


def vectors(issues: dict[int, dict], kind: str) -> np.ndarray:
    """Cached embeddings. kind: title | full (title + cleaned body) | raw (title + untouched body)."""
    # The name carries a hash of the code that shapes the text, so editing it can never reuse stale vectors.
    code = b"".join((ROOT / "firstpass" / f).read_bytes() for f in ("text.py", "embed.py"))
    path = WORK / f"vec_{kind}_{hashlib.sha1(code).hexdigest()[:8]}.npy"
    if path.exists():
        v = np.load(path)
        if len(v) == len(issues):
            return v
    v = Embedder()([doc_text(r, kind) for r in issues.values()])
    np.save(path, v)
    return v


def doc_text(r: dict, kind: str, hide: set[int] = frozenset()) -> str:
    body = {"title": "", "full": r["text"], "raw": r["body"]}[kind]
    return mask_refs(r["title"] + "\n" + body, set(hide))
