"""Stage 04: per-case metrics from real images, expert references and model masks.

Writes (in $LA_RESULTS_DIR/<run_name>/): units.csv.gz, pairs.csv.gz, consensus.csv.gz, issues.csv.gz,
cases.csv.gz (metadata), usable_models.json. Per-case results are cached, so interrupted runs resume.
"""
import _bootstrap
from _bootstrap import fail

import json
import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from lineage_audit.config import (config_hash, env_int, get_paths, load_datasets, load_experiment, load_models,
                                  load_training_datasets)
from lineage_audit.datasets import DataNotFoundError, Dataset
from lineage_audit.lineage import build_graph
from lineage_audit.models import applies_to, prediction_source
from lineage_audit.pipeline import CaseResult, cache_key, compute_case, concat, load_cached, save_cached

log = logging.getLogger("units")


def _work(ds, case, sources, mm, cache_file):
    res = load_cached(cache_file)
    if res is None:
        if not sources:  # no model produced output for this case: nothing to audit, do not read the image
            return CaseResult([], [], [], [{"dataset": ds.key, "case_id": case, "model": "", "structure": "*",
                                            "issue": "no_model_predictions"}])
        try:
            res = compute_case(ds, case, sources, mm)
        except (EOFError, OSError, ValueError) as exc:  # truncated/corrupt file: record it, keep going
            return CaseResult([], [], [], [{"dataset": ds.key, "case_id": case, "model": "", "structure": "*",
                                            "issue": f"unreadable_file: {type(exc).__name__}: {str(exc)[:120]}"}])
        save_cached(cache_file, res)
    return res


def main() -> None:
    exp = load_experiment()
    paths = get_paths(exp)
    paths.ensure()
    mm = float(exp["spacing_mm"])
    n_jobs = env_int("LA_N_JOBS", 2)
    graph = build_graph(load_models(only_enabled=False), load_training_datasets(), exp["lineage"]["weight_mode"])
    models_cfg = load_models(only_enabled=True)

    all_results: list[CaseResult] = []
    case_tables = []
    usable: dict[str, list[str]] = {}
    for dkey, cfg in load_datasets().items():
        ds = Dataset(dkey, cfg, paths.data_dir)
        try:
            cases = ds.eval_cases(exp.get("max_cases_per_dataset"), int(exp["seed"]))
        except DataNotFoundError as exc:
            fail(str(exc))
        splits = (cfg.get("eval_filter") or {}).get("values")
        sources = {}
        for m, mcfg in models_cfg.items():
            if not applies_to(mcfg, dkey):
                continue
            if graph.is_contaminated(m, cfg.get("training_dataset_key"), splits) and exp["contamination_policy"] == "exclude":
                log.info("%s: excluding %s (training data include this dataset)", dkey, m)
                continue
            src = prediction_source(m, mcfg, ds, paths)
            have = sum(src.exists(c) for c in cases["case_id"])
            if have == 0:
                log.warning("%s: no predictions found for model %s (run stage 03 or add precomputed outputs)", dkey, m)
                continue
            if have < len(cases):
                log.warning("%s: model %s has predictions for only %d/%d cases", dkey, m, have, len(cases))
            sources[m] = src
        if not sources:
            log.warning("%s: no usable models -> dataset skipped", dkey)
            continue
        usable[dkey] = sorted(sources)
        key = cache_key(dkey, list(sources), ds.structures, mm, json.dumps({m: str(s.templates) for m, s in sources.items()}))
        cdir = paths.run_dir / "cache" / "units" / dkey / key
        log.info("%s: %d cases, models=%s, grid %.1f mm, %d jobs", dkey, len(cases), sorted(sources), mm, n_jobs)
        gen = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_work)(ds, c, {m: s for m, s in sources.items() if s.exists(c)}, mm, cdir / f"{c}.pkl.gz")
            for c in cases["case_id"])
        results = list(tqdm(gen, total=len(cases), desc=dkey))
        all_results.extend(results)
        ct = cases.copy()
        ct.insert(0, "dataset", dkey)
        case_tables.append(ct)

    if not all_results:
        fail("Nothing to compute: no dataset had usable models. Run scripts 01-03 first.", code=1)

    tables = concat(all_results)
    if tables["units"].empty:
        fail("No (case, structure, model) units were produced. See issues.csv.gz.", code=1)
    for name, df in tables.items():
        df.to_csv(paths.run_dir / f"{name}.csv.gz", index=False)
    pd.concat(case_tables, ignore_index=True).to_csv(paths.run_dir / "cases.csv.gz", index=False)
    (paths.run_dir / "usable_models.json").write_text(json.dumps({"config_hash": config_hash(), "usable": usable}, indent=2))

    u = tables["units"]
    log.info("units: %d rows | %d datasets | %d models | %d structures", len(u), u["dataset"].nunique(), u["model"].nunique(), u["structure"].nunique())
    med = u.groupby(["dataset", "structure", "model"])["dice_ref"].median()
    suspicious = med[med < 0.3]
    if len(suspicious):
        log.warning("Median Dice < 0.3 for %d (dataset, structure, model) groups - possible label-convention mismatch "
                    "(e.g. left/right swapped or wrong label id). Inspect before trusting results:\n%s", len(suspicious), suspicious.to_string())
    if len(tables["issues"]):
        log.warning("%d data issues recorded (missing/empty files); summary:\n%s", len(tables["issues"]),
                    tables["issues"].groupby(["dataset", "issue"]).size().to_string())


if __name__ == "__main__":
    main()
