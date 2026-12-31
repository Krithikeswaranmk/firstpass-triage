"""Ranking and classification metrics, written out so they can be read and tested."""
from __future__ import annotations

import math
import random


def rr(ranked, gold) -> float:
    return next((1 / (i + 1) for i, d in enumerate(ranked) if d in gold), 0.0)


def ndcg(ranked, gold, k=10) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return dcg / ideal if ideal else 0.0


def hit(ranked, gold, k) -> float:
    return float(any(d in gold for d in ranked[:k]))


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(xs, n=2000, seed=0) -> tuple[float, float]:
    xs, rng = list(xs), random.Random(seed)
    if not xs:
        return (0.0, 0.0)
    ms = sorted(mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return ms[int(n * 0.025)], ms[int(n * 0.975)]


def paired_ci(a, b, n=2000, seed=0) -> tuple[float, float, float]:
    """Mean of b - a over the same examples, with a 95% bootstrap interval."""
    d = [y - x for x, y in zip(a, b, strict=True)]
    return (mean(d), *bootstrap_ci(d, n, seed))
