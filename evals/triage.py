"""Run the whole agent on labelled cases. `python -m evals.triage dev --model openai/gpt-oss-20b`

Safe to stop and restart: finished calls are cached, and when the daily quota runs out the partial
result is saved with the number of cases that really ran.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from evals.build_cases import strip_steps
from evals.common import ROOT, WORK, doc_text, load_corpus, vectors
from evals.metrics import bootstrap_ci, mean, prf
from firstpass.agent import CANDIDATES, judge
from firstpass.embed import Embedder
from firstpass.index import HybridIndex, to_day
from firstpass.llm import LLM, LLMError, QuotaExhausted, default_providers
from firstpass.text import clean, mask_refs

# Groq list price per million tokens (input, output), read from console.groq.com/docs/models on 2026-12-30.
PRICE = {"openai/gpt-oss-120b": (0.33, 0.71), "openai/gpt-oss-20b": (0.17, 0.36)}


def run(split: str, model: str, tag: str, k: int) -> dict:
    issues = load_corpus()
    ids = list(issues)
    created = np.array([r["created"] for r in issues.values()])
    days = np.array([to_day(r["created"]) for r in issues.values()])
    ix = HybridIndex(ids, [r["title"] for r in issues.values()], [r["text"] for r in issues.values()], vectors(issues, "full"))
    emb, llm = Embedder(), LLM(default_providers(model)[:1], WORK / "llm.sqlite")
    if not llm.providers:
        raise SystemExit("GROQ_API_KEY is not set.")
    cases = [c for c in json.loads((ROOT / "data/triage_cases.json").read_text()) if c["split"] == split]
    rows, stopped = [], None
    for n, c in enumerate(cases):
        r, hide = issues[c["id"]], set(c.get("hide_refs", []))
        body = mask_refs(strip_steps(r["body"]) if c["kind"] == "stripped" else r["body"], hide)
        title = mask_refs(r["title"], hide)
        text = clean(body).text
        vec = emb([doc_text({"title": title, "text": text, "body": body}, "full")])[0]
        # A stripped issue must not find its own full version, and nothing filed later is visible.
        hits = ix.search(title, text, vec, k, created < r["created"], age_days=to_day(r["created"]) - days)
        cands = [{**{f: issues[i][f] for f in ("id", "title", "text")}, "state": "closed" if issues[i]["closed"] else "open",
                  "reason": issues[i]["resolution"], "closed": issues[i]["closed"]} for i, _ in hits]
        try:
            t = judge({"id": c["id"], "title": title, "body": body}, cands, llm, max_wait=600)
        except QuotaExhausted as e:
            stopped = str(e)
            break
        except LLMError as e:
            rows.append({**c, "decision": "error", "why": str(e)[:200], "candidates": [i for i, _ in hits]})
            print(f"{n + 1}/{len(cases)} #{c['id']} error: {str(e)[:200]}", flush=True)
            if len(rows) >= 3 and all(x["decision"] == "error" for x in rows[-3:]):
                raise SystemExit("Three calls in a row failed, so I stopped. See the errors above.") from e
            continue
        rows.append({**c, "title": title, "decision": t.decision, "duplicate_of": t.duplicate_of, "why": t.why,
                     "matches": t.matches, "questions": t.questions, "warnings": t.warnings, "candidates": t.candidates,
                     "usage": t.usage})
        print(f"{n + 1}/{len(cases)} #{c['id']} want {c['expect']}, got {t.decision}", flush=True)
    out = {"split": split, "model": model, "tag": tag, "candidates": k, "cases_total": len(cases), "cases_run": len(rows),
           "stopped": stopped, "scores": score(rows, model), "rows": rows}
    name = f"triage_{split}_{model.split('/')[-1]}_{tag}.json"
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / name).write_text(json.dumps(out, indent=1) + "\n")
    return out


def right(r: dict) -> bool:
    return r["decision"] == r["expect"] and (r["expect"] != "duplicate" or r["duplicate_of"] in r["gold"])


def score(rows: list[dict], model: str) -> dict:
    ok = [r for r in rows if r["decision"] != "error"]
    # Duplicates the reviewer accepted after reading them, although the dataset does not list them.
    path = ROOT / "data/found_duplicates.json"
    found = {tuple(p) for p in json.loads(path.read_text())["same"]} if path.exists() else set()
    dup = [r for r in ok if r["expect"] == "duplicate"]
    named = [r for r in ok if r["decision"] == "duplicate"]
    good = [r for r in named if r["duplicate_of"] in r.get("gold", []) or (r["id"], r["duplicate_of"]) in found]
    hits = [float(r["decision"] == "duplicate" and r in good) for r in dup]
    want = [r for r in ok if r["expect"] == "needs_info" and r not in good]
    said = [r for r in ok if r["decision"] == "needs_info"]
    both = [r for r in want if r["decision"] == "needs_info"]
    other = [r for r in ok if r["expect"] != "duplicate" and not (r["decision"] == "duplicate" and r in good)]
    s = {
        "errors": len(rows) - len(ok),
        "duplicate": {"cases": len(dup), "original_in_candidates": sum(bool(set(r["gold"]) & set(r["candidates"])) for r in dup),
                      "found": int(sum(hits)), "recall": round(mean(hits), 3), "recall_ci95": [round(x, 3) for x in bootstrap_ci(hits)],
                      "named": len(named), "named_right": len(good),
                      "named_right_in_dataset": sum(r["duplicate_of"] in r.get("gold", []) for r in named),
                      "precision": round(len(good) / len(named), 3) if named else None},
        "needs_info": {k: round(v, 3) for k, v in prf(len(both), len(said) - len(both), len(want) - len(both)).items()},
        "other_decisions_right": f"{sum(right(r) for r in other)}/{len(other)}",
        "all_right": f"{sum(right(r) or r in good for r in ok)}/{len(ok)}",
    }
    if ok:
        tin, tout = mean(r["usage"]["tokens_in"] for r in ok), mean(r["usage"]["tokens_out"] for r in ok)
        secs = sorted(r["usage"]["seconds"] for r in ok)
        pi, po = PRICE.get(model, (0, 0))
        s["per_issue"] = {"tokens_in": round(tin), "tokens_out": round(tout), "usd_at_list_price": round((tin * pi + tout * po) / 1e6, 5),
                          "seconds_p50": secs[len(secs) // 2], "seconds_p95": secs[min(len(secs) - 1, int(len(secs) * 0.95))]}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--candidates", type=int, default=CANDIDATES)
    ap.add_argument("--rescore", action="store_true", help="score a saved run again, without calling a model")
    a = ap.parse_args()
    if a.rescore:
        path = ROOT / "reports" / f"triage_{a.split}_{a.model.split('/')[-1]}_{a.tag}.json"
        out = json.loads(path.read_text())
        out["scores"] = score(out["rows"], a.model)
        path.write_text(json.dumps(out, indent=1) + "\n")
    else:
        out = run(a.split, a.model, a.tag, a.candidates)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
