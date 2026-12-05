"""RQ1: do models with overlapping training lineage make the *same* mistakes more often than chance?

For a pair of models (a, b) on one dataset, an "error" is dice_ref < tau for a (case, structure) unit. If
a and b erred independently *given the unit's difficulty stratum*, the joint error rate would equal

    expected = sum_k  share_k * P(err_a | stratum k) * P(err_b | stratum k)

Strata are structure x reference-volume tercile (a coarse control for how hard a unit is). The excess
joint error (observed - expected) is computed per pair, with a case-cluster bootstrap CI and a
within-stratum permutation p-value. The scientific quantity is the CONTRAST between lineage-sharing pairs
and lineage-independent pairs, because both kinds of pair face the same cases and the same difficulty.

Limits (reported, not hidden): strata only partly control for shared difficulty; the number of model pairs
is small, so the contrast generalises over cases but not over the population of possible models.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from .lineage import LineageGraph


def _strata(units: pd.DataFrame, n_vol: int) -> pd.Series:
    ref = units.drop_duplicates(["dataset", "case_id", "structure"])[["dataset", "case_id", "structure", "ref_vol_ml"]].copy()
    ref["vol_bin"] = ref.groupby(["dataset", "structure"])["ref_vol_ml"].transform(
        lambda x: pd.qcut(x.rank(method="first"), q=min(n_vol, max(1, len(x))), labels=False, duplicates="drop"))
    ref["stratum"] = ref["structure"].astype(str) + "|" + ref["vol_bin"].astype(str)
    return ref.set_index(["dataset", "case_id", "structure"])["stratum"]


def _obs_exp(ea: np.ndarray, eb: np.ndarray, strata: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    W = w.sum()
    if W <= 0:
        return float("nan"), float("nan")
    obs = float((w * ea * eb).sum() / W)
    Wk = np.bincount(strata, weights=w)
    with np.errstate(invalid="ignore", divide="ignore"):
        pa = np.where(Wk > 0, np.bincount(strata, weights=w * ea) / Wk, 0.0)
        pb = np.where(Wk > 0, np.bincount(strata, weights=w * eb) / Wk, 0.0)
    return obs, float((Wk * pa * pb).sum() / W)


def pair_table(units: pd.DataFrame, graph: LineageGraph, tau: float, independence_threshold: float,
               n_boot: int, n_perm: int, n_vol: int, seed: int, ci: float = 0.95) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-pair table, sharing-vs-independent contrast table) for all datasets in `units`."""
    st = _strata(units, n_vol)
    u = units.join(st.rename("stratum"), on=["dataset", "case_id", "structure"])
    u["err"] = (u["dice_ref"] < tau).astype(float)
    rng = np.random.RandomState(seed)
    pair_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []

    for ds, sub in u.groupby("dataset"):
        models = sorted(sub["model"].unique())
        if len(models) < 2:
            continue
        cases = np.array(sorted(sub["case_id"].unique()))
        case_code = {c: i for i, c in enumerate(cases)}
        boot_counts = [np.bincount(rng.randint(0, len(cases), size=len(cases)), minlength=len(cases)) for _ in range(n_boot)]
        per_pair_boot: dict[tuple[str, str], np.ndarray] = {}
        per_pair_group: dict[tuple[str, str], str] = {}

        for a, b in combinations(models, 2):
            ja = sub[sub["model"] == a].set_index(["case_id", "structure"])
            jb = sub[sub["model"] == b].set_index(["case_id", "structure"])
            both = ja[["err", "stratum"]].join(jb[["err"]], lsuffix="_a", rsuffix="_b", how="inner").reset_index()
            if len(both) < 30:
                continue
            ea, eb = both["err_a"].to_numpy(), both["err_b"].to_numpy()
            strata_codes, strata_names = pd.factorize(both["stratum"])
            cc = np.array([case_code[c] for c in both["case_id"]])
            obs, exp = _obs_exp(ea, eb, strata_codes, np.ones(len(both)))
            boots = np.empty((n_boot, 2))
            for i, bc in enumerate(boot_counts):
                boots[i] = _obs_exp(ea, eb, strata_codes, bc[cc].astype(float))
            excess_b = boots[:, 0] - boots[:, 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio_b = boots[:, 0] / boots[:, 1]
            # within-stratum permutation of b's errors (preserves marginals and strata)
            idx_by_s = [np.where(strata_codes == k)[0] for k in range(len(strata_names))]
            ge = 0
            for _ in range(n_perm):
                perm_b = eb.copy()
                for ix in idx_by_s:
                    perm_b[ix] = eb[rng.permutation(ix)]
                if (ea * perm_b).mean() >= (ea * eb).mean() - 1e-12:
                    ge += 1
            ov = graph.overlap(a, b)
            group = "sharing" if ov > independence_threshold else "independent"
            lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
            rb = ratio_b[np.isfinite(ratio_b)]
            pair_rows.append({
                "dataset": ds, "tau": tau, "model_a": a, "model_b": b, "overlap": ov, "group": group,
                "n_units": len(both), "n_cases": int(len(np.unique(cc))), "err_rate_a": float(ea.mean()),
                "err_rate_b": float(eb.mean()), "joint_obs": obs, "joint_expected": exp,
                "excess": obs - exp, "excess_lo": float(np.percentile(excess_b, lo_q)),
                "excess_hi": float(np.percentile(excess_b, hi_q)),
                "ratio": obs / exp if exp > 0 else float("nan"),
                "ratio_lo": float(np.percentile(rb, lo_q)) if len(rb) else float("nan"),
                "ratio_hi": float(np.percentile(rb, hi_q)) if len(rb) else float("nan"),
                "perm_p": (1 + ge) / (1 + n_perm),
            })
            per_pair_boot[(a, b)] = excess_b
            per_pair_group[(a, b)] = group

        sharing = [k for k, g in per_pair_group.items() if g == "sharing"]
        indep = [k for k, g in per_pair_group.items() if g == "independent"]
        if sharing and indep:
            es = np.mean([per_pair_boot[k] for k in sharing], axis=0)
            ei = np.mean([per_pair_boot[k] for k in indep], axis=0)
            diff = es - ei
            lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
            point_s = np.mean([r["excess"] for r in pair_rows if r["dataset"] == ds and r["group"] == "sharing" and r["tau"] == tau])
            point_i = np.mean([r["excess"] for r in pair_rows if r["dataset"] == ds and r["group"] == "independent" and r["tau"] == tau])
            contrast_rows.append({
                "dataset": ds, "tau": tau, "n_pairs_sharing": len(sharing), "n_pairs_independent": len(indep),
                "mean_excess_sharing": float(point_s), "mean_excess_independent": float(point_i),
                "contrast": float(point_s - point_i), "contrast_lo": float(np.percentile(diff, lo_q)),
                "contrast_hi": float(np.percentile(diff, hi_q)),
            })
    return pd.DataFrame(pair_rows), pd.DataFrame(contrast_rows)


def all_model_miss(units: pd.DataFrame, tau: float, n_vol: int) -> pd.DataFrame:
    """Fraction of units that EVERY model gets wrong vs the independence expectation (per dataset)."""
    st = _strata(units, n_vol)
    u = units.join(st.rename("stratum"), on=["dataset", "case_id", "structure"])
    u["err"] = (u["dice_ref"] < tau).astype(float)
    rows = []
    for ds, sub in u.groupby("dataset"):
        wide = sub.pivot_table(index=["case_id", "structure", "stratum"], columns="model", values="err", aggfunc="first").dropna()
        if wide.shape[1] < 3 or len(wide) < 30:
            continue
        obs = float(wide.min(axis=1).mean())
        w = wide.reset_index()
        exp = 0.0
        for _, g in w.groupby("stratum"):
            exp += len(g) / len(w) * float(np.prod([g[m].mean() for m in wide.columns]))
        rows.append({"dataset": ds, "tau": tau, "n_models": wide.shape[1], "n_units": len(wide),
                     "all_miss_observed": obs, "all_miss_expected_if_independent": exp,
                     "ratio": obs / exp if exp > 0 else float("nan")})
    return pd.DataFrame(rows)
