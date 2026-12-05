"""RQ3: subgroup discovery with FDR control, and whether label-free estimates reproduce the true disparities.

Unit of analysis is the CASE (errors of one case's structures are averaged), so subgroup tests respect the
clustering of structures within a patient. For each candidate subgroup (single metadata level, or a
conjunction of up to `max_order` levels of different variables) we compute

    true gap  = mean case error rate in subgroup - in complement          (needs expert references)
    est. gap  = mean case predicted risk in subgroup - in complement      (needs NO references)

with Mann-Whitney U p-values for each, Benjamini-Hochberg FDR across all candidate subgroups, and then
compare the two: rank correlation of gaps, sign agreement, and overlap of the FDR-significant subgroup sets.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from .stats import benjamini_hochberg

META_VARS = ["sex", "age_bin", "site", "manufacturer", "scanner", "pathology", "study_type"]


def add_age_bins(cases: pd.DataFrame, bins: list[float]) -> pd.DataFrame:
    cases = cases.copy()
    if "age" in cases.columns:
        age = pd.to_numeric(cases["age"], errors="coerce")
        labels = [f"{int(lo)}-{int(hi) if hi < 150 else '+'}" for lo, hi in zip(bins[:-1], bins[1:])]
        cases["age_bin"] = pd.cut(age, bins=bins, labels=labels, right=False).astype("object")
    return cases


def _case_level(scores: pd.DataFrame, cases: pd.DataFrame, tau: float, est_cols: list[str]) -> pd.DataFrame:
    s = scores.copy()
    s["true_err"] = (s["dice_ref"] < tau).astype(float)
    agg = s.groupby("case_id").agg(true_err=("true_err", "mean"), n_units=("true_err", "size"),
                                   **{c: (c, "mean") for c in est_cols})
    return agg.join(cases.set_index("case_id"), how="inner").reset_index()


def _candidates(df: pd.DataFrame, variables: list[str], max_order: int, min_cases: int):
    levels = {v: sorted(df[v].dropna().astype(str).unique()) for v in variables}
    for order in range(1, max_order + 1):
        for vs in combinations(variables, order):
            for combo in _product([levels[v] for v in vs]):
                mask = np.ones(len(df), dtype=bool)
                for v, lv in zip(vs, combo):
                    mask &= (df[v].astype(str) == lv).to_numpy()
                n = int(mask.sum())
                if min_cases <= n <= len(df) - min_cases:
                    yield " & ".join(f"{v}={lv}" for v, lv in zip(vs, combo)), mask


def _product(lists):
    if not lists:
        yield ()
        return
    for x in lists[0]:
        for rest in _product(lists[1:]):
            yield (x, *rest)


def _mwu(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2 or (np.ptp(np.concatenate([a, b])) == 0):
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def subgroup_analysis(scores: pd.DataFrame, cases: pd.DataFrame, tau: float, est_cols: list[str],
                      max_order: int, min_cases: int, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (subgroup table, summary table with one row per estimator)."""
    variables = [v for v in META_VARS if v in cases.columns and cases[v].nunique(dropna=True) >= 2]
    if not variables:
        return pd.DataFrame(), pd.DataFrame()
    df = _case_level(scores, cases, tau, est_cols)
    rows = []
    for name, mask in _candidates(df, variables, max_order, min_cases):
        r: dict[str, Any] = {"subgroup": name, "n_cases": int(mask.sum()),
                             "order": name.count("&") + 1}
        t_in, t_out = df.loc[mask, "true_err"].to_numpy(), df.loc[~mask, "true_err"].to_numpy()
        r["true_rate"] = float(t_in.mean())
        r["true_gap"] = float(t_in.mean() - t_out.mean())
        r["p_true"] = _mwu(t_in, t_out)
        for c in est_cols:
            e_in, e_out = df.loc[mask, c].to_numpy(), df.loc[~mask, c].to_numpy()
            r[f"gap_{c}"] = float(np.nanmean(e_in) - np.nanmean(e_out))
            r[f"p_{c}"] = _mwu(e_in[~np.isnan(e_in)], e_out[~np.isnan(e_out)])
        rows.append(r)
    sg = pd.DataFrame(rows)
    if sg.empty:
        return sg, pd.DataFrame()
    sg["sig_true"], sg["q_true"] = benjamini_hochberg(sg["p_true"].to_numpy(), alpha)
    summ = []
    for c in est_cols:
        sg[f"sig_{c}"], sg[f"q_{c}"] = benjamini_hochberg(sg[f"p_{c}"].to_numpy(), alpha)
        ok = sg[["true_gap", f"gap_{c}"]].dropna()
        rho = float(spearmanr(ok["true_gap"], ok[f"gap_{c}"]).statistic) if len(ok) > 2 else float("nan")
        sign = float((np.sign(ok["true_gap"]) == np.sign(ok[f"gap_{c}"])).mean()) if len(ok) else float("nan")
        st, se = sg["sig_true"].to_numpy(), sg[f"sig_{c}"].to_numpy()
        inter, union = int((st & se).sum()), int((st | se).sum())
        summ.append({"estimator": c, "tau": tau, "n_subgroups": len(sg), "spearman_gap": rho,
                     "sign_agreement": sign, "n_sig_true": int(st.sum()), "n_sig_est": int(se.sum()),
                     "sig_precision": inter / se.sum() if se.sum() else float("nan"),
                     "sig_recall": inter / st.sum() if st.sum() else float("nan"),
                     "sig_jaccard": inter / union if union else float("nan")})
    return sg, pd.DataFrame(summ)
