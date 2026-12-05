"""RQ2: can each risk score find real labelling errors? Paired comparisons and the pre-specified verdict.

The expert reference only enters here, as the target `dice_ref < tau`. Nothing is hard-coded: every number
in the output files is computed from the score table, and the verdict is derived mechanically from the
decision rule in configs/experiment.yaml.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .scoring import BASELINE_RISKS
from .stats import (auroc, average_precision, cluster_bootstrap, expected_calibration_error,
                    paired_diff_ci, recall_at_budget)

MAIN_CANDIDATE = "learned_lineage"        # supervised combiner WITH lineage features
UNSUP_CANDIDATE = "risk_lineage"          # label-free lineage-discounted agreement
LINEAGE_DERIVED = {"risk_lineage", "risk_indep", "risk_shared", "risk_gap", "learned_lineage"}
LEARNED = ["learned_plaus", "learned_consensus", "learned_lineage"]


def oof_col(name: str, tau: float) -> str:
    return f"oof_{name}__t{tau:g}"


def method_columns(df: pd.DataFrame, tau: float) -> dict[str, str]:
    """Method name -> column holding its risk score (higher = riskier) at error threshold `tau`."""
    cols: dict[str, str] = {}
    for c in BASELINE_RISKS + ["risk_lineage", "risk_indep"]:
        if c in df.columns:
            cols[c] = c
    for n in LEARNED:
        if oof_col(n, tau) in df.columns:
            cols[n] = oof_col(n, tau)
    for c in df.columns:
        if c.startswith("ext_"):
            cols[c] = c
    return cols


def dataset_status(sub: pd.DataFrame, independence_threshold: float, graph_overlap: dict[tuple[str, str], float]) -> dict[str, Any]:
    models = sorted(sub["model"].unique())
    ov = [graph_overlap[(a, b)] for i, a in enumerate(models) for b in models[i + 1:]]
    return {
        "models": models,
        "n_models": len(models),
        "has_independent_pair": any(o <= independence_threshold for o in ov),
        "has_sharing_pair": any(o > independence_threshold for o in ov),
        "lineage_evaluable": len(models) >= 3 and any(o <= independence_threshold for o in ov) and any(o > independence_threshold for o in ov),
    }


def _metrics_row(y: np.ndarray, s: np.ndarray, budget: float, is_prob: bool) -> dict[str, float]:
    ok = ~np.isnan(s)
    yy, ss = y[ok], s[ok]
    return {
        "n": int(ok.sum()),
        "coverage": float(ok.mean()),
        "auroc": auroc(yy, ss),
        "ap": average_precision(yy, ss),
        f"recall@{budget:.0%}": recall_at_budget(yy, ss, budget),
        "ece": expected_calibration_error(yy, ss) if is_prob and len(yy) else float("nan"),
    }


def evaluate_dataset(sub: pd.DataFrame, tau: float, methods: dict[str, str], exp: dict[str, Any],
                     with_ci: bool) -> dict[str, Any]:
    y = (sub["dice_ref"].to_numpy() < tau)
    clusters = sub["case_id"].to_numpy()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    out: dict[str, Any] = {"tau": tau, "n_units": int(len(y)), "n_errors": n_pos,
                           "error_rate": float(y.mean()) if len(y) else float("nan"),
                           "n_cases": int(len(np.unique(clusters))),
                           "underpowered": n_pos < int(exp["min_positives"]),
                           "evaluable": n_pos >= 2 and n_neg >= 2, "metrics": {}, "paired": {}}
    if not out["evaluable"]:
        return out
    budget = float(exp["review_budget"])
    b = exp["bootstrap"]
    for name, col in methods.items():
        s = sub[col].to_numpy(dtype=float)
        row = _metrics_row(y, s, budget, is_prob=name in LEARNED)
        if with_ci and row["n"] > 0 and not np.isnan(row["auroc"]):
            ok = ~np.isnan(s)
            res = cluster_bootstrap(y[ok], {name: s[ok]}, clusters[ok], auroc, int(b["n"]), int(exp["seed"]), float(b["ci"]))
            row["auroc_lo"], row["auroc_hi"] = res[name]["lo"], res[name]["hi"]
        out["metrics"][name] = row
    if not with_ci:
        return out

    def paired(cand: str, ref: str) -> dict[str, float] | None:
        if cand not in methods or ref not in methods:
            return None
        a, r = sub[methods[cand]].to_numpy(float), sub[methods[ref]].to_numpy(float)
        ok = ~(np.isnan(a) | np.isnan(r))
        if ok.sum() < 20 or y[ok].sum() < 2 or (~y[ok]).sum() < 2:
            return None
        d = paired_diff_ci(y[ok], a[ok], r[ok], clusters[ok], int(b["n"]), int(exp["seed"]), float(b["ci"]))
        d["n"] = int(ok.sum())
        return d

    # strongest non-lineage method on this dataset (by point-estimate AUROC => conservative for our claim)
    others = {n: m["auroc"] for n, m in out["metrics"].items() if n not in LINEAGE_DERIVED and not np.isnan(m["auroc"])}
    out["best_other"] = max(others, key=others.get) if others else None
    unsup_others = {n: v for n, v in others.items() if n not in LEARNED}
    out["best_unsup_other"] = max(unsup_others, key=unsup_others.get) if unsup_others else None

    comps = {
        "MAIN: learned_lineage vs best non-lineage": (MAIN_CANDIDATE, out["best_other"]),
        "ABLATION: learned_lineage vs learned_consensus": (MAIN_CANDIDATE, "learned_consensus"),
        "UNSUP: risk_lineage vs best unsupervised baseline": (UNSUP_CANDIDATE, out["best_unsup_other"]),
        "UNSUP: risk_lineage vs risk_consensus": (UNSUP_CANDIDATE, "risk_consensus"),
    }
    for other in [n for n in methods if n not in LINEAGE_DERIVED]:
        comps[f"learned_lineage vs {other}"] = (MAIN_CANDIDATE, other)
    for label, (cand, ref) in comps.items():
        if ref is None:
            continue
        res = paired(cand, ref)
        if res is not None:
            out["paired"][label] = {"candidate": cand, "reference": ref, **res}
    return out


def decide(per_dataset: dict[str, dict[str, Any]], comparison_label: str, exp: dict[str, Any]) -> dict[str, Any]:
    """Mechanical application of the pre-specified rule. No manual override."""
    rule = exp["decision"]
    rows = []
    for ds, res in per_dataset.items():
        p = (res.get("paired") or {}).get(comparison_label)
        if not res.get("evaluable") or p is None:
            rows.append({"dataset": ds, "evaluable": False})
            continue
        rows.append({"dataset": ds, "evaluable": True, "reference": p["reference"], "auroc_gain": p["est"],
                     "ci_lo": p["lo"], "ci_hi": p["hi"], "supported": bool(p["lo"] > 0),
                     "significantly_worse": bool(p["hi"] < 0), "underpowered": bool(res.get("underpowered"))})
    n_eval = sum(r["evaluable"] for r in rows)
    n_sup = sum(r.get("supported", False) for r in rows)
    if n_sup >= int(rule["min_datasets_supported"]):
        verdict = "SUPPORTED"
    elif n_eval >= int(rule["min_datasets_total"]):
        verdict = "NOT SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"
    return {"comparison": comparison_label, "verdict": verdict, "n_evaluable_datasets": n_eval,
            "n_datasets_supported": n_sup, "rule": rule, "datasets": rows}
