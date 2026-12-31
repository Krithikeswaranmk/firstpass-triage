"""Hybrid search over one repository's issues: fielded BM25 plus dense vectors, fused by rank."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy import sparse

from .text import tokenize


def to_day(stamp: str) -> float:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() / 86400


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.vocab: dict[str, int] = {}
        rows, cols = [], []
        for i, doc in enumerate(docs):
            for t in doc:
                cols.append(self.vocab.setdefault(t, len(self.vocab)))
                rows.append(i)
        n = len(docs)
        tf = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, max(1, len(self.vocab))))
        tf.sum_duplicates()
        length = np.asarray(tf.sum(1)).ravel()
        df = np.asarray((tf > 0).sum(0)).ravel()
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * length / max(length.mean() if n else 1.0, 1e-9))
        coo = tf.tocoo()
        data = idf[coo.col] * coo.data * (k1 + 1) / (coo.data + norm[coo.row])
        self.m = sparse.csc_matrix((data.astype(np.float32), (coo.row, coo.col)), shape=tf.shape)

    def scores(self, query: list[str]) -> np.ndarray:
        cols = [self.vocab[t] for t in set(query) if t in self.vocab]
        if not cols:
            return np.zeros(self.m.shape[0], np.float32)
        return np.asarray(self.m[:, cols].sum(1)).ravel()


@dataclass
class SearchConfig:
    title_weight: float = 1.0
    body_weight: float = 1.0
    dense: bool = True
    sparse: bool = True
    dense_weight: float = 1.5
    rrf_k: int = 20
    pool: int = 300
    recency_days: float | None = 30.0  # None turns the age discount off


class HybridIndex:
    def __init__(self, ids: list[int], titles: list[str], bodies: list[str], vectors: np.ndarray):
        self.ids = np.array(ids)
        self.pos = {int(i): p for p, i in enumerate(ids)}
        self.title = BM25([tokenize(t) for t in titles], b=0.3)
        self.body = BM25([tokenize(b) for b in bodies])
        self.vec = vectors

    def search(self, title: str, body: str, vector: np.ndarray, k: int = 50, allowed: np.ndarray | None = None,
               cfg: SearchConfig | None = None, age_days: np.ndarray | None = None) -> list[tuple[int, float]]:
        cfg = cfg or SearchConfig()
        lists = []
        if cfg.sparse:
            q = tokenize(title + "\n" + body)
            lists.append((1.0, cfg.title_weight * self.title.scores(tokenize(title))
                          + cfg.body_weight * self.body.scores(q)))
        if cfg.dense:
            lists.append((cfg.dense_weight, self.vec @ vector))
        fused = np.zeros(len(self.ids), np.float64)
        for w, s in lists:
            if allowed is not None:
                s = np.where(allowed, s, -np.inf)
            top = np.argsort(-s, kind="stable")[: cfg.pool]
            top = top[np.isfinite(s[top])]
            fused[top] += w / (cfg.rrf_k + 1 + np.arange(len(top)))
        if cfg.recency_days and age_days is not None:
            # People hit the same new bug in the same weeks: in the tuning set the median gap between a report and
            # its duplicate is 16 days. A slow power-law discount helps those without burying old, close matches.
            fused /= np.sqrt(1 + np.maximum(age_days, 0) / cfg.recency_days)
        best = np.argsort(-fused, kind="stable")[:k]
        return [(int(self.ids[p]), float(fused[p])) for p in best if fused[p] > 0]
