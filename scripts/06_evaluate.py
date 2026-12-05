"""Stage 06 (RQ2): how well does each score find real errors, and is the lineage-aware score better?

Writes rq2_metrics.csv, rq2_paired.csv, verdict.json. The verdict is computed mechanically from the
pre-specified rule in configs/experiment.yaml; there is no manual override anywhere in the code.
"""
import _bootstrap
from _bootstrap import fail

import json
import logging

import pandas as pd

from lineage_audit.config import config_hash, get_paths, load_experiment
from lineage_audit.evaluate import decide, evaluate_dataset, method_columns

log = logging.getLogger("evaluate")


def main() -> None:
    exp = load_experiment()
    run = get_paths(exp).run_dir
    if not (run / "audit_scores.csv.gz").exists():
        fail("audit_scores.csv.gz missing. Run scripts/05_score_labels.py first.", code=1)
    df = pd.read_csv(run / "audit_scores.csv.gz", dtype={"case_id": str})
    meta = json.loads((run / "scoring_meta.json").read_text())
    primary = float(exp["primary_threshold"])

    metric_rows, paired_rows = [], []
    by_tau: dict[float, dict[str, dict]] = {}
    for tau in [float(t) for t in exp["error_thresholds"]]:
        methods = method_columns(df, tau)
        by_tau[tau] = {}
        for ds, sub in df.groupby("dataset"):
            res = evaluate_dataset(sub.reset_index(drop=True), tau, methods, exp, with_ci=(tau == primary))
            st = meta["dataset_status"].get(ds, {})
            res["lineage_evaluable"] = bool(st.get("lineage_evaluable"))
            res["models"] = st.get("models")
            res["cv_scheme_used"] = st.get("cv_scheme_used")
            if not res["lineage_evaluable"]:
                res["evaluable"] = False
                res["not_evaluable_reason"] = ("needs >=3 models with both a lineage-sharing and a lineage-independent pair; "
                                               f"have {st.get('models')}")
            by_tau[tau][ds] = res
            for name, m in res.get("metrics", {}).items():
                metric_rows.append({"dataset": ds, "tau": tau, "method": name, "n_errors": res["n_errors"],
                                    "error_rate": res["error_rate"], "underpowered": res["underpowered"], **m})
            for label, p in res.get("paired", {}).items():
                paired_rows.append({"dataset": ds, "tau": tau, "comparison": label, **p})

    pd.DataFrame(metric_rows).to_csv(run / "rq2_metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(run / "rq2_paired.csv", index=False)

    main_label = "MAIN: learned_lineage vs best non-lineage"
    unsup_label = "UNSUP: risk_lineage vs best unsupervised baseline"
    ablation_label = "ABLATION: learned_lineage vs learned_consensus"
    verdict = {
        "config_hash": config_hash(), "primary_threshold": primary,
        "main": decide(by_tau[primary], main_label, exp),
        "unsupervised": decide(by_tau[primary], unsup_label, exp),
        "ablation": decide(by_tau[primary], ablation_label, exp),
        "unverified_lineage_edges": meta.get("unverified_lineage_edges"),
        "note": ("Verdicts apply the rule in configs/experiment.yaml:decision to the paired cluster-bootstrap CI of the AUROC gain "
                 "against the strongest non-lineage method (selected by point-estimate on the same data, which is conservative). "
                 "Lineage edges flagged unverified make the lineage score only as reliable as the documentation behind them."),
    }
    (run / "verdict.json").write_text(json.dumps(verdict, indent=2, default=float))

    print("\n=== RQ2 summary (tau = %.2f) ===" % primary)
    for ds, res in by_tau[primary].items():
        print(f"\n[{ds}] models={res.get('models')} errors={res['n_errors']}/{res['n_units']} units "
              f"({res['n_cases']} cases) lineage_evaluable={res['lineage_evaluable']} underpowered={res['underpowered']}")
        for name, m in sorted(res.get("metrics", {}).items(), key=lambda kv: -(kv[1]["auroc"] if kv[1]["auroc"] == kv[1]["auroc"] else -1)):
            ci = f" [{m['auroc_lo']:.3f},{m['auroc_hi']:.3f}]" if "auroc_lo" in m else ""
            print(f"   {name:<22} AUROC {m['auroc']:.3f}{ci}  AP {m['ap']:.3f}  n={m['n']}")
        for label in (main_label, unsup_label, ablation_label):
            p = res.get("paired", {}).get(label)
            if p:
                print(f"   >> {label}: ref={p['reference']} gain={p['est']:+.3f} CI [{p['lo']:+.3f},{p['hi']:+.3f}]")
    for k in ("main", "unsupervised", "ablation"):
        v = verdict[k]
        print(f"\nVERDICT ({k}): {v['verdict']}   evaluable datasets={v['n_evaluable_datasets']}, supported on={v['n_datasets_supported']}")
    print(f"\nFiles written in {run}")


if __name__ == "__main__":
    main()
