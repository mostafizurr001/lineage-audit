"""Stage 07 (RQ1): is shared error larger between models with overlapping training lineage?"""
import _bootstrap
from _bootstrap import fail

import json
import logging

import pandas as pd

from lineage_audit.config import get_paths, load_experiment, load_models, load_training_datasets
from lineage_audit.correlation import all_model_miss, pair_table
from lineage_audit.lineage import build_graph

log = logging.getLogger("rq1")


def main() -> None:
    exp = load_experiment()
    run = get_paths(exp).run_dir
    if not (run / "units.csv.gz").exists():
        fail("units.csv.gz missing. Run scripts/04_compute_units.py first.", code=1)
    units = pd.read_csv(run / "units.csv.gz", dtype={"case_id": str})
    graph = build_graph(load_models(only_enabled=False), load_training_datasets(), exp["lineage"]["weight_mode"])
    c = exp["correlation"]
    thr = float(exp["lineage"]["independence_threshold"])
    pairs_all, contrast_all, miss_all = [], [], []
    for tau in [float(t) for t in exp["error_thresholds"]]:
        p, k = pair_table(units, graph, tau, thr, int(c["n_bootstrap"]), int(c["n_permutations"]),
                          int(c["volume_strata"]), int(exp["seed"]), float(exp["bootstrap"]["ci"]))
        pairs_all.append(p)
        contrast_all.append(k)
        miss_all.append(all_model_miss(units, tau, int(c["volume_strata"])))
    pairs = pd.concat(pairs_all, ignore_index=True)
    contrast = pd.concat(contrast_all, ignore_index=True)
    miss = pd.concat(miss_all, ignore_index=True)
    pairs.to_csv(run / "rq1_pairs.csv", index=False)
    contrast.to_csv(run / "rq1_contrast.csv", index=False)
    miss.to_csv(run / "rq1_all_model_miss.csv", index=False)

    if pairs.empty:
        print("No model pair had >= 30 shared units; need >= 2 models on a dataset.")
        return
    pd.set_option("display.width", 200)
    prim = float(exp["primary_threshold"])
    print(f"\n=== RQ1 pairs (tau={prim}) ===")
    print(pairs[pairs.tau == prim][["dataset", "model_a", "model_b", "overlap", "group", "n_units", "joint_obs",
                                     "joint_expected", "excess", "excess_lo", "excess_hi", "ratio", "perm_p"]].round(4).to_string(index=False))
    print(f"\n=== Sharing-vs-independent contrast (tau={prim}); positive = more shared error between lineage relatives ===")
    cc = contrast[contrast.tau == prim] if "tau" in contrast.columns else contrast
    print(cc.round(4).to_string(index=False) if len(cc) else
          "Not available: needs at least one lineage-sharing AND one lineage-independent pair on a dataset.")
    print(f"\n=== Error that EVERY model makes vs independence expectation (tau={prim}) ===")
    mm = miss[miss.tau == prim] if "tau" in miss.columns else miss
    print(mm.round(4).to_string(index=False) if len(mm) else "Not available (needs >= 3 models).")


if __name__ == "__main__":
    main()
