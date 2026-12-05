"""Stage 09: assemble REPORT.md + figures from the files written by stages 04-08 (no new computation of results)."""
import _bootstrap
from _bootstrap import fail

import importlib.metadata as md
import json
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from lineage_audit.config import config_hash, get_paths, load_experiment, load_models


def _table(path, cols=None, floatfmt=3) -> str:
    if not path.exists():
        return "_not produced (stage not run or not applicable)_\n"
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return "_empty (no rows for this analysis)_\n"
    if df.empty:
        return "_empty_\n"
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    return df.round(floatfmt).to_markdown(index=False) + "\n" if hasattr(df, "to_markdown") and _has_tabulate() else "```\n" + df.round(floatfmt).to_string(index=False) + "\n```\n"


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    exp = load_experiment()
    paths = get_paths(exp)
    run = paths.run_dir
    if not (run / "verdict.json").exists():
        fail("verdict.json missing. Run stage 06 first.", code=1)
    v = json.loads((run / "verdict.json").read_text())
    prim = float(exp["primary_threshold"])

    metrics = pd.read_csv(run / "rq2_metrics.csv")
    figdir = run / "figures"
    figdir.mkdir(exist_ok=True)
    m = metrics[metrics.tau == prim]
    for ds, sub in m.groupby("dataset"):
        sub = sub.sort_values("auroc")
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(sub) + 1.5))
        err = None
        if "auroc_lo" in sub:
            err = [sub["auroc"] - sub["auroc_lo"], sub["auroc_hi"] - sub["auroc"]]
        ax.barh(sub["method"], sub["auroc"], xerr=err, color="#4C78A8")
        ax.axvline(0.5, color="grey", ls="--", lw=0.8)
        ax.set_xlabel(f"AUROC for flagging labels with Dice < {prim}")
        ax.set_title(f"{ds}")
        fig.tight_layout()
        fig.savefig(figdir / f"auroc_{ds}.png", dpi=150)
        plt.close(fig)

    pkgs = {}
    for p in ["numpy", "pandas", "scikit-learn", "nibabel", "SimpleITK", "scipy"] + [c.get("pip_package") for c in load_models(False).values() if c.get("pip_package")]:
        try:
            pkgs[p] = md.version(p)
        except md.PackageNotFoundError:
            pkgs[p] = "not installed"

    lines = [
        "# Lineage-aware label auditing: results report",
        "",
        f"Run `{exp['run_name']}` | config hash `{config_hash()}` | primary error threshold: Dice < {prim}",
        "",
        "> Every number below was computed by the pipeline from real public data. The verdicts apply a rule fixed in",
        "> `configs/experiment.yaml` before any result existed. Read the limitations at the end.",
        "",
        "## Verdicts",
        "",
    ]
    for k, title in (("main", "Main (learned combiner with lineage features vs strongest non-lineage method)"),
                     ("unsupervised", "Label-free (lineage-discounted agreement vs strongest unsupervised baseline)"),
                     ("ablation", "Ablation (same learner with vs without lineage features)")):
        x = v[k]
        lines += [f"### {title}", f"**{x['verdict']}** - evaluable datasets: {x['n_evaluable_datasets']}, "
                  f"datasets where the 95% CI of the AUROC gain excludes 0 (positive): {x['n_datasets_supported']}", ""]
        rows = [r for r in x["datasets"]]
        if rows:
            lines.append(pd.DataFrame(rows).round(3).to_string(index=False).join(["```\n", "\n```"]))
        lines.append("")
    lines += ["## RQ2 - per-method performance", "", _table(run / "rq2_metrics.csv"), "",
              "## RQ2 - paired comparisons", "", _table(run / "rq2_paired.csv"), "",
              "## RQ1 - shared error vs lineage overlap", "", _table(run / "rq1_pairs.csv"), "",
              _table(run / "rq1_contrast.csv"), "", _table(run / "rq1_all_model_miss.csv"), "",
              "## RQ3 - subgroup disparities", "", _table(run / "rq3_summary.csv"), "",
              "## Provenance", "", f"Python {platform.python_version()} on {platform.platform()}", "",
              "\n".join(f"- {k}: {val}" for k, val in pkgs.items()), "",
              "## Lineage edges not verified against primary sources", ""]
    lines += [f"- {a} <- {b}: {c}" for a, b, c in v.get("unverified_lineage_edges", [])] or ["- none"]
    lines += ["", "## Limitations (always applicable)", "",
              "- The expert references are themselves partly AI-assisted (TotalSegmentator, AMOS); \"error\" means disagreement with an imperfect reference.",
              "- The lineage graph is documented ancestry, not a measured quantity; unverified edges above bound the credibility of every lineage result.",
              "- Dice is computed on a decimated grid (see `spacing_mm`), which slightly favours large structures.",
              "- Strongest-baseline selection uses the same data as the comparison (conservative against the proposed method).",
              "- With few models there are few model pairs; RQ1 generalises over cases, not over the population of possible models."]
    (run / "REPORT.md").write_text("\n".join(lines))
    print(f"Wrote {run / 'REPORT.md'} and {len(list(figdir.glob('*.png')))} figure(s)")


if __name__ == "__main__":
    main()
