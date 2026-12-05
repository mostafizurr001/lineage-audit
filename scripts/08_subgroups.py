"""Stage 08 (RQ3): subgroup discovery (FDR-controlled) and agreement of label-free vs reference-based disparities."""
import _bootstrap
from _bootstrap import fail

import logging

import pandas as pd

from lineage_audit.config import get_paths, load_experiment
from lineage_audit.evaluate import oof_col
from lineage_audit.subgroups import add_age_bins, subgroup_analysis

log = logging.getLogger("rq3")


def main() -> None:
    exp = load_experiment()
    run = get_paths(exp).run_dir
    if not (run / "audit_scores.csv.gz").exists():
        fail("audit_scores.csv.gz missing. Run scripts/05_score_labels.py first.", code=1)
    scores = pd.read_csv(run / "audit_scores.csv.gz", dtype={"case_id": str})
    cases = pd.read_csv(run / "cases.csv.gz", dtype={"case_id": str})
    tau = float(exp["primary_threshold"])
    sg_cfg = exp["subgroups"]
    cases = add_age_bins(cases, sg_cfg["age_bins"])

    est_candidates = [oof_col("learned_lineage", tau), oof_col("learned_consensus", tau), oof_col("learned_plaus", tau),
                      "risk_lineage", "risk_consensus"]
    all_sg, all_sum = [], []
    for ds, sub in scores.groupby("dataset"):
        meta = cases[cases["dataset"] == ds].drop(columns=["dataset"])
        est_cols = [c for c in est_candidates if c in sub.columns and sub[c].notna().any()]
        if not est_cols:
            continue
        sg, summ = subgroup_analysis(sub, meta, tau, est_cols, int(sg_cfg["max_order"]), int(sg_cfg["min_cases"]), float(sg_cfg["fdr_alpha"]))
        if sg.empty:
            log.warning("%s: no metadata variables with >=2 levels (or no subgroup with >=%d cases) -> skipped", ds, sg_cfg["min_cases"])
            continue
        sg.insert(0, "dataset", ds)
        summ.insert(0, "dataset", ds)
        all_sg.append(sg)
        all_sum.append(summ)
    if not all_sg:
        print("No dataset offered usable metadata for subgroup analysis (e.g. AMOS ships no per-case table).")
        return
    sg, summ = pd.concat(all_sg, ignore_index=True), pd.concat(all_sum, ignore_index=True)
    sg.to_csv(run / "rq3_subgroups.csv", index=False)
    summ.to_csv(run / "rq3_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n=== RQ3: how well do label-free estimates reproduce true subgroup disparities (tau={tau}) ===")
    print(summ.round(3).to_string(index=False))
    top = sg[sg["sig_true"]].sort_values("p_true").head(15)
    print("\nTop FDR-significant subgroups by TRUE error (vs expert reference):")
    print(top[["dataset", "subgroup", "n_cases", "true_rate", "true_gap", "q_true"]].round(4).to_string(index=False) if len(top) else "  none at the configured FDR level")


if __name__ == "__main__":
    main()
