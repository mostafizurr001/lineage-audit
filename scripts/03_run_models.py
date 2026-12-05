"""Stage 03: run the enabled segmentation models on the evaluation cases (resumable).

  python scripts/03_run_models.py                       # all enabled models x datasets x eval cases
  python scripts/03_run_models.py --model totalsegmentator --limit 3
  python scripts/03_run_models.py --probe moose --dataset totalsegmentator_ct   # run 1 case, print output tree

Cases whose outputs already exist are skipped. Models that are not runnable (not installed, env var missing)
are skipped with an explanation; precomputed predictions can instead be placed by hand under
$LA_PREDICTIONS_DIR/<model>/<dataset>/<case>/ in the layout declared in configs/models.yaml.
"""
import _bootstrap
from _bootstrap import fail

import argparse
import logging

import pandas as pd
from tqdm import tqdm

from lineage_audit.config import env_str, get_paths, load_datasets, load_experiment, load_models
from lineage_audit.datasets import DataNotFoundError, Dataset
from lineage_audit.lineage import build_graph
from lineage_audit.config import load_training_datasets
from lineage_audit.models import (applies_to, pred_root, prediction_source, requirements_unmet, run_model_on_case, tree)

log = logging.getLogger("run_models")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N evaluation cases")
    ap.add_argument("--case", default=None, help="run one specific evaluation case (use with --dataset)")
    ap.add_argument("--probe", default=None, metavar="MODEL", help="run one case with MODEL and print its output tree")
    ap.add_argument("--include-contaminated", action="store_true",
                    help="also run models whose training data include the evaluation set (normally skipped)")
    args = ap.parse_args()

    exp = load_experiment()
    paths = get_paths(exp)
    paths.ensure()
    device = env_str("LA_DEVICE", "cpu")
    models = load_models(only_enabled=True)
    if args.probe:
        allm = load_models(only_enabled=False)
        if args.probe not in allm:
            fail(f"Unknown model {args.probe}")
        models = {args.probe: allm[args.probe]}
        args.limit = 1
    elif args.model:
        if args.model not in models:
            fail(f"Model '{args.model}' is not enabled in configs/models.yaml")
        models = {args.model: models[args.model]}
    graph = build_graph(load_models(only_enabled=False), load_training_datasets(), exp["lineage"]["weight_mode"])

    dcfg = load_datasets(only_enabled=True)
    if args.dataset:
        dcfg = {args.dataset: load_datasets(only_enabled=False)[args.dataset]}

    log_rows = []
    for dkey, cfg in dcfg.items():
        ds = Dataset(dkey, cfg, paths.data_dir)
        try:
            seed = int(exp["seed"])
            if args.case:
                available_cases = ds.eval_cases(None, seed)["case_id"].tolist()
                if args.case not in available_cases:
                    fail(f"Case '{args.case}' is not an evaluation case in dataset '{dkey}'")
                cases = [args.case]
            else:
                cases = ds.eval_cases(args.limit or exp.get("max_cases_per_dataset"), seed)["case_id"].tolist()
        except DataNotFoundError as exc:
            fail(str(exc))
        splits = (cfg.get("eval_filter") or {}).get("values")
        for mname, mcfg in models.items():
            if not applies_to(mcfg, dkey) or mcfg.get("source") == "dataset_files":
                continue
            if not args.include_contaminated and graph.is_contaminated(mname, cfg.get("training_dataset_key"), splits):
                log.info("skip %s on %s: documented training data include this dataset (use --include-contaminated to override)", mname, dkey)
                continue
            problems = requirements_unmet(mcfg)
            if problems:
                log.warning("skip %s: %s", mname, "; ".join(problems))
                continue
            src = prediction_source(mname, mcfg, ds, paths)
            todo = [c for c in cases if not src.exists(c)] if not args.probe else cases
            log.info("%s on %s: %d/%d cases to run (device=%s)", mname, dkey, len(todo), len(cases), device)
            for c in tqdm(todo, desc=f"{mname}:{dkey}"):
                row = run_model_on_case(mname, mcfg, ds, c, paths, device, ds.structures, paths.run_dir / "model_logs")
                log_rows.append(row)
                if row["returncode"] != 0:
                    log.error("%s failed on %s (rc=%s): %s", mname, c, row["returncode"], row.get("stderr_tail", "")[-300:])
            if args.probe:
                root = pred_root(paths, mname, dkey) / cases[0]
                print(f"\nOutput tree of {mname} for case {cases[0]} ({root}):")
                print("\n".join("  " + t for t in tree(root)))
                print("\nCompare with `output.path_templates` / `label_map` for this model in configs/models.yaml.")

    if log_rows:
        out = paths.run_dir / "model_run_log.csv"
        df = pd.DataFrame(log_rows)
        if out.exists():
            df = pd.concat([pd.read_csv(out), df], ignore_index=True)
        df.to_csv(out, index=False)
        log.info("Run log: %s", out)


if __name__ == "__main__":
    main()
