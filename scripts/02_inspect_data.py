"""Stage 02: verify that the data on disk matches configs/datasets.yaml, and print the lineage assumptions.

Fails loudly (non-zero exit) if a dataset is missing or malformed. Writes data/inventory_<dataset>.csv.
"""
import _bootstrap
from _bootstrap import fail

import argparse

from lineage_audit.config import (get_paths, load_datasets, load_experiment, load_models,
                                  load_training_datasets)
from lineage_audit.datasets import DataNotFoundError, Dataset
from lineage_audit.lineage import build_graph


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=None, help="check only this dataset (default: all enabled)")
    args = ap.parse_args()

    exp = load_experiment()
    paths = get_paths(exp)
    cfgs = load_datasets(only_enabled=args.dataset is None)
    if args.dataset:
        all_cfgs = load_datasets(only_enabled=False)
        if args.dataset not in all_cfgs:
            fail(f"Unknown dataset {args.dataset}")
        cfgs = {args.dataset: all_cfgs[args.dataset]}

    graph = build_graph(load_models(only_enabled=False), load_training_datasets(), exp["lineage"]["weight_mode"])
    bad = 0
    for key, cfg in cfgs.items():
        print(f"\n=== {key}  (layout_status: {cfg.get('layout_status')}) ===")
        ds = Dataset(key, cfg, paths.data_dir)
        try:
            cases = ds.cases()
            ev = ds.eval_cases(exp.get("max_cases_per_dataset"), int(exp["seed"]))
            print(f"cases found: {len(cases)}   evaluation cases: {len(ev)}")
            print("metadata columns:", [c for c in ev.columns if c not in {'case_id', 'rel_path'}] or "none")
            c0 = ev.iloc[0]["case_id"]
            grid = ds.grid(c0, float(exp["spacing_mm"]))
            ref = ds.load_reference(c0, grid)
            found = [s for s, m in ref.items() if m is not None]
            empty = [s for s, m in ref.items() if m is not None and not m.any()]
            miss = [s for s, m in ref.items() if m is None]
            print(f"case {c0}: grid {grid.shape} @ {grid.spacing[0]:.1f}x{grid.spacing[1]:.1f}x{grid.spacing[2]:.1f} mm; "
                  f"reference structures found {len(found)}/{len(ds.structures)}")
            if miss:
                print("  missing in reference:", miss)
            if empty:
                print("  empty in this case:", empty)
            ev.to_csv(paths.data_dir / f"inventory_{key}.csv", index=False)
            if len(found) == 0:
                bad += 1
                print("  [FAIL] no reference structure could be read -> fix reference.path_templates / label_map")
        except DataNotFoundError as exc:
            bad += 1
            print(f"  [FAIL] {exc}")

    print("\n=== Lineage assumptions (edit configs/models.yaml; unverified edges decide your results) ===")
    for m, d, ev_ in graph.unverified_edges():
        print(f"  UNVERIFIED  {m} <- {d}: {ev_}")
    print("\nPairwise training-lineage overlap (enabled+disabled models):")
    print(graph.overlap_matrix().round(2).to_string())
    print("\nContamination of each model on each enabled dataset (True = excluded under contamination_policy=exclude):")
    for key, cfg in cfgs.items():
        splits = (cfg.get("eval_filter") or {}).get("values")
        row = {m: graph.is_contaminated(m, cfg.get("training_dataset_key"), splits) for m in load_models(only_enabled=True)}
        print(f"  {key}: {row}")

    if bad:
        fail(f"{bad} dataset(s) failed validation (see above).", code=1)
    print("\nAll checked datasets are readable.")


if __name__ == "__main__":
    main()
