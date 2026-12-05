"""Turn the per-case tables into ground-truth-free risk scores and learned combiners.

Convention: every `risk_*` column is "higher = more likely this AI label is wrong". Risk columns are
derived only from model masks and the image; the expert reference enters solely through the target
`dice_ref` (evaluation) and, for the learned combiners, through cross-fitted training labels.

Unsupervised scores (no labels needed):
  risk_consensus   1 - mean Dice to all other models                       (naive consensus baseline)
  risk_majority    1 - Dice to the leave-one-out majority vote
  risk_staple_loo  1 - Dice to the leave-one-out STAPLE consensus
  risk_staple_all  1 - Dice to the all-model STAPLE consensus (audited model included)
  risk_lineage     1 - lineage-discounted Dice (weights w_a = 1 - overlap(audited, a))      <- proposed
  risk_indep       1 - mean Dice to lineage-independent auditors (overlap <= threshold)     <- proposed
  risk_shared      1 - mean Dice to lineage-sharing auditors (overlap > threshold)
  risk_gap         risk_indep - risk_shared  (agrees with its "relatives" but not with outsiders => suspicious)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES
from .lineage import LineageGraph

KEYS = ["dataset", "case_id", "structure", "model"]

BASELINE_RISKS = ["risk_consensus", "risk_majority", "risk_staple_loo", "risk_staple_all"]
LINEAGE_RISKS = ["risk_lineage", "risk_indep", "risk_shared", "risk_gap"]
PLAUS_Z = ["z_log_vol", "z_sphericity", "z_fill", "z_int_mean", "z_int_std", "z_cz", "z_cy", "z_cx"]
PLAUS_RAW = ["f_n_cc", "f_lcc_frac", "f_empty"]

FEATURE_SETS = {
    "learned_plaus": PLAUS_Z + PLAUS_RAW,
    "learned_consensus": PLAUS_Z + PLAUS_RAW + ["risk_consensus", "risk_majority", "risk_staple_loo"],
    "learned_lineage": PLAUS_Z + PLAUS_RAW + ["risk_consensus", "risk_majority", "risk_staple_loo",
                                              "risk_lineage", "risk_indep", "risk_shared", "risk_gap"],
}


def _long_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Symmetrise: one row per (audited model, auditor)."""
    a = pairs.rename(columns={"model_a": "model", "model_b": "auditor"})
    b = pairs.rename(columns={"model_b": "model", "model_a": "auditor"})
    return pd.concat([a, b], ignore_index=True)


def robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    if not np.isfinite(mad) or mad < 1e-9:
        return (x - med) * 0.0
    return (x - med) / mad


def build_audit_frame(units: pd.DataFrame, pairs: pd.DataFrame, cons: pd.DataFrame,
                      graph: LineageGraph, independence_threshold: float) -> pd.DataFrame:
    df = units.merge(cons, on=KEYS, how="left")

    if len(pairs):
        lp = _long_pairs(pairs)
        lp["overlap"] = [graph.overlap(m, a) for m, a in zip(lp["model"], lp["auditor"])]
        lp["w"] = (1.0 - lp["overlap"]).clip(lower=0.0)
        lp["wd"] = lp["w"] * lp["dice_ab"]
        lp["indep"] = lp["overlap"] <= independence_threshold
        g = lp.groupby(KEYS)
        agg = pd.DataFrame({
            "mean_dice_all": g["dice_ab"].mean(),
            "n_auditors": g["dice_ab"].size(),
            "wd_sum": g["wd"].sum(),
            "w_sum": g["w"].sum(),
        })
        ind = lp[lp["indep"]].groupby(KEYS)["dice_ab"].agg(["mean", "size"]).rename(
            columns={"mean": "mean_dice_indep", "size": "n_indep"})
        sh = lp[~lp["indep"]].groupby(KEYS)["dice_ab"].agg(["mean", "size"]).rename(
            columns={"mean": "mean_dice_shared", "size": "n_shared"})
        agg = agg.join(ind, how="left").join(sh, how="left").reset_index()
        df = df.merge(agg, on=KEYS, how="left")
    else:
        for c in ["mean_dice_all", "n_auditors", "wd_sum", "w_sum", "mean_dice_indep", "n_indep",
                  "mean_dice_shared", "n_shared"]:
            df[c] = np.nan

    df["risk_consensus"] = 1.0 - df["mean_dice_all"]
    df["risk_majority"] = 1.0 - df["dice_majority_loo"]
    df["risk_staple_loo"] = 1.0 - df["dice_staple_loo"]
    df["risk_staple_all"] = 1.0 - df["dice_staple_all"]
    df["risk_lineage"] = 1.0 - df["wd_sum"] / df["w_sum"].where(df["w_sum"] > 1e-9)
    df["risk_indep"] = 1.0 - df["mean_dice_indep"]
    df["risk_shared"] = 1.0 - df["mean_dice_shared"]
    df["risk_gap"] = df["risk_indep"] - df["risk_shared"]
    for c in ("n_indep", "n_shared"):
        df[c] = df[c].fillna(0)

    # transductive robust z-scores of plausibility features within (dataset, structure, model); no labels used
    grp = ["dataset", "structure", "model"]
    for raw, z in (("f_log_vol", "z_log_vol"), ("f_sphericity", "z_sphericity"), ("f_fill", "z_fill"),
                   ("f_int_mean", "z_int_mean"), ("f_int_std", "z_int_std"),
                   ("f_cz", "z_cz"), ("f_cy", "z_cy"), ("f_cx", "z_cx")):
        df[z] = df.groupby(grp)[raw].transform(robust_z)
    return df


# --------------------------------------------------------------------------------------------------
# Cross-fitted learned combiners
# --------------------------------------------------------------------------------------------------

def make_learner(C: float, seed: int):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=2000, random_state=seed),
    )


def assign_folds(df: pd.DataFrame, group_col: str, n_splits: int, seed: int) -> pd.Series:
    """Deterministic grouped fold assignment, computed once per dataset and shared by all feature sets."""
    folds = pd.Series(-1, index=df.index, dtype=int)
    for ds, sub in df.groupby("dataset"):
        groups = sub[group_col].astype(str)
        uniq = np.array(sorted(groups.unique()))
        k = min(n_splits, len(uniq))
        perm = np.random.RandomState(seed).permutation(len(uniq))
        mapping = {g: int(i % k) for i, g in zip(range(len(uniq)), uniq[perm])}
        folds.loc[sub.index] = groups.map(mapping).values
    return folds


def crossfit(df: pd.DataFrame, features: list[str], target: pd.Series, scheme: str, folds: pd.Series,
             C: float, seed: int) -> pd.Series:
    """Out-of-fold predicted error probability for every row.

    scheme="leave_one_dataset_out": train on all other datasets, predict the held-out one (needs >= 2
    datasets). scheme="grouped_kfold": within-dataset grouped K-fold (groups = sites or cases).
    """
    out = pd.Series(np.nan, index=df.index, dtype=float)
    X = df[features]
    if scheme == "leave_one_dataset_out":
        for ds in df["dataset"].unique():
            te = df["dataset"] == ds
            tr = ~te
            if target[tr].nunique() < 2:
                continue
            model = make_learner(C, seed).fit(X[tr], target[tr])
            out[te] = model.predict_proba(X[te])[:, 1]
    elif scheme == "grouped_kfold":
        for ds in df["dataset"].unique():
            in_ds = df["dataset"] == ds
            for f in sorted(folds[in_ds].unique()):
                te = in_ds & (folds == f)
                tr = in_ds & (folds != f)
                if tr.sum() == 0 or target[tr].nunique() < 2:
                    continue
                model = make_learner(C, seed).fit(X[tr], target[tr])
                out[te] = model.predict_proba(X[te])[:, 1]
    else:
        raise ValueError(f"Unknown cv scheme {scheme}")
    return out
