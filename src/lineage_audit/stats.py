"""Statistics: AUROC, average precision, recall at budget, calibration, cluster bootstrap, BH-FDR."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties. NaN if only one class is present."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(score, dtype=float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    return float(average_precision_score(y, score))


def recall_at_budget(y: np.ndarray, score: np.ndarray, budget: float) -> float:
    """Fraction of true errors among the top `budget` fraction of labels ranked by risk."""
    y = np.asarray(y, dtype=bool)
    if y.sum() == 0:
        return float("nan")
    k = max(1, int(np.ceil(budget * len(y))))
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")[:k]
    return float(y[order].sum() / y.sum())


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            ece += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(ece)


def _cluster_index(clusters: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    uniq, inv = np.unique(clusters, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
    return uniq, groups


def cluster_bootstrap(y: np.ndarray, scores: dict[str, np.ndarray], clusters: np.ndarray,
                      metric: Callable[[np.ndarray, np.ndarray], float], n_boot: int, seed: int,
                      ci: float = 0.95) -> dict[str, dict[str, float]]:
    """Resample clusters (cases) with replacement; the same resample is used for every score (paired).

    Returns {name: {"est","lo","hi"}} and, for every pair of names, the paired difference under the key
    "a - b" (est/lo/hi/p_le_0 where p_le_0 is the bootstrap fraction of resamples with difference <= 0).
    """
    rng = np.random.RandomState(seed)
    _, groups = _cluster_index(np.asarray(clusters))
    names = list(scores)
    est = {n: metric(y, scores[n]) for n in names}
    draws = {n: np.empty(n_boot) for n in names}
    for b in range(n_boot):
        pick = rng.randint(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        for n in names:
            draws[n][b] = metric(y[idx], scores[n][idx])
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    out: dict[str, dict[str, float]] = {}
    for n in names:
        d = draws[n][~np.isnan(draws[n])]
        out[n] = {"est": est[n], "lo": float(np.percentile(d, lo_q)) if len(d) else float("nan"),
                  "hi": float(np.percentile(d, hi_q)) if len(d) else float("nan")}
    for i, a in enumerate(names):
        for b_ in names[i + 1:]:
            diff = draws[a] - draws[b_]
            diff = diff[~np.isnan(diff)]
            out[f"{a} - {b_}"] = {"est": est[a] - est[b_],
                                  "lo": float(np.percentile(diff, lo_q)) if len(diff) else float("nan"),
                                  "hi": float(np.percentile(diff, hi_q)) if len(diff) else float("nan"),
                                  "p_le_0": float((diff <= 0).mean()) if len(diff) else float("nan")}
    return out


def paired_diff_ci(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, clusters: np.ndarray, n_boot: int,
                   seed: int, ci: float = 0.95, metric: Callable = auroc) -> dict[str, float]:
    res = cluster_bootstrap(y, {"a": s_a, "b": s_b}, clusters, metric, n_boot, seed, ci)
    return res["a - b"]


def benjamini_hochberg(pvals: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """BH step-up. Returns (reject mask, adjusted q-values). NaN p-values are never rejected."""
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return np.zeros(p.shape, dtype=bool), q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    tmp = np.empty(m)
    tmp[order] = adj
    q[ok] = tmp
    return (q <= alpha) & ok, q
