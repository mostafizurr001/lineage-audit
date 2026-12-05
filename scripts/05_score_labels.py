"""Stage 05: ground-truth-free risk scores (baselines + lineage-aware) and cross-fitted learned combiners.

Outputs audit_scores.csv.gz (one row per audited AI label) and scoring_meta.json.
External baseline scores (e.g. Quality Sentinel) can be dropped as CSVs into
  $LA_RESULTS_DIR/<run>/external_scores/<name>.csv   with columns: dataset,case_id,structure,model,risk
and are evaluated exactly like the built-in baselines (see README).
"""
import _bootstrap
from _bootstrap import fail

import json
import logging

import numpy as np
import pandas as pd

from lineage_audit.config import (config_hash, get_paths, load_experiment, load_models, load_training_datasets)
from lineage_audit.evaluate import dataset_status, oof_col
from lineage_audit.lineage import build_graph
from lineage_audit.scoring import FEATURE_SETS, KEYS, assign_folds, build_audit_frame, crossfit

log = logging.getLogger("score")


def main() -> None:
    exp = load_experiment()
    paths = get_paths(exp)
    run = paths.run_dir
    for f in ("units", "pairs", "consensus", "cases"):
        if not (run / f"{f}.csv.gz").exists():
            fail(f"{run / (f + '.csv.gz')} not found. Run scripts/04_compute_units.py first.", code=1)
    units = pd.read_csv(run / "units.csv.gz")
    pairs = pd.read_csv(run / "pairs.csv.gz") if (run / "pairs.csv.gz").stat().st_size > 20 else pd.DataFrame()
    cons = pd.read_csv(run / "consensus.csv.gz")
    cases = pd.read_csv(run / "cases.csv.gz", dtype={"case_id": str})
    for d in (units, pairs, cons):
        if len(d):
            d["case_id"] = d["case_id"].astype(str)

    graph = build_graph(load_models(only_enabled=False), load_training_datasets(), exp["lineage"]["weight_mode"])
    thr = float(exp["lineage"]["independence_threshold"])
    df = build_audit_frame(units, pairs if len(pairs) else pd.DataFrame(columns=["dataset", "case_id", "structure", "model_a", "model_b", "dice_ab"]),
                           cons, graph, thr)

    # optional external baseline scores
    ext_dir = run / "external_scores"
    for f in sorted(ext_dir.glob("*.csv")) if ext_dir.exists() else []:
        e = pd.read_csv(f, dtype={"case_id": str})
        need = set(KEYS + ["risk"])
        if not need <= set(e.columns):
            fail(f"{f} must have columns {sorted(need)}; has {list(e.columns)}")
        df = df.merge(e[KEYS + ["risk"]].rename(columns={"risk": f"ext_{f.stem}"}), on=KEYS, how="left")
        log.info("Imported external baseline '%s' (%d/%d units matched)", f.stem, df[f"ext_{f.stem}"].notna().sum(), len(df))

    # fold groups for grouped CV
    meta_site = cases.set_index(["dataset", "case_id"]).get("site")
    df["fold_group"] = df["case_id"]
    if exp["cv"]["group_by"] == "site" and meta_site is not None:
        site = pd.Series(list(zip(df["dataset"], df["case_id"]))).map(meta_site.to_dict())
        n_sites = site.groupby(df["dataset"].values).nunique()
        use_site = df["dataset"].map(lambda d: n_sites.get(d, 0) >= 3).to_numpy()
        df["fold_group"] = np.where(use_site & site.notna().to_numpy(), site.astype(str).to_numpy(), df["case_id"].to_numpy())
    df = df.reset_index(drop=True)
    folds = assign_folds(df, "fold_group", int(exp["cv"]["n_splits"]), int(exp["seed"]))

    status = {}
    multi = []
    for ds, sub in df.groupby("dataset"):
        ov = {(a, b): graph.overlap(a, b) for a in sub["model"].unique() for b in sub["model"].unique() if a != b}
        status[ds] = dataset_status(sub, thr, ov)
        if status[ds]["n_models"] >= 2:
            multi.append(ds)

    scheme_req = exp["cv"]["scheme"]
    scheme = scheme_req
    if scheme == "leave_one_dataset_out" and len(multi) < 2:
        scheme = "grouped_kfold"
        log.warning("Only %d multi-model dataset(s): falling back from leave_one_dataset_out to grouped_kfold. "
                    "Learned-combiner results are then within-dataset (site-held-out when sites exist).", len(multi))

    C, seed = float(exp["cv"]["C"]), int(exp["seed"])
    is_multi = df["dataset"].isin(multi)
    for tau in exp["error_thresholds"]:
        y = (df["dice_ref"] < float(tau)).astype(int)
        for name, feats in FEATURE_SETS.items():
            col = oof_col(name, float(tau))
            df[col] = np.nan
            if name != "learned_plaus":
                sub_idx = df.index[is_multi]
                if len(sub_idx) == 0:
                    continue
                df.loc[sub_idx, col] = crossfit(df.loc[sub_idx], feats, y.loc[sub_idx], scheme, folds.loc[sub_idx], C, seed)
            else:  # plausibility-only learner also applies to single-producer datasets (within-dataset CV)
                if scheme == "leave_one_dataset_out":
                    m_idx = df.index[is_multi]
                    df.loc[m_idx, col] = crossfit(df.loc[m_idx], feats, y.loc[m_idx], scheme, folds.loc[m_idx], C, seed)
                    s_idx = df.index[~is_multi]
                    if len(s_idx):
                        df.loc[s_idx, col] = crossfit(df.loc[s_idx], feats, y.loc[s_idx], "grouped_kfold", folds.loc[s_idx], C, seed)
                else:
                    df[col] = crossfit(df, feats, y, "grouped_kfold", folds, C, seed)

    for ds in status:
        status[ds]["cv_scheme_used"] = scheme if ds in multi else "grouped_kfold (single producer)"
    df.to_csv(run / "audit_scores.csv.gz", index=False)
    (run / "scoring_meta.json").write_text(json.dumps({
        "config_hash": config_hash(), "cv_scheme_requested": scheme_req, "cv_scheme_used": scheme,
        "dataset_status": status,
        "overlap_matrix": graph.overlap_matrix().round(4).to_dict(),
        "unverified_lineage_edges": [list(e) for e in graph.unverified_edges()],
    }, indent=2))
    for ds, s in status.items():
        log.info("%s: models=%s lineage_evaluable=%s", ds, s["models"], s["lineage_evaluable"])
    if not any(s["lineage_evaluable"] for s in status.values()):
        log.warning("No dataset is lineage-evaluable (needs >=3 models incl. at least one lineage-sharing AND one "
                    "lineage-independent pair). Stages 06-08 will report baselines but the verdict will be INCONCLUSIVE.")
    log.info("Wrote %s (%d rows)", run / "audit_scores.csv.gz", len(df))


if __name__ == "__main__":
    main()
