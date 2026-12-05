"""Per-case metric computation (stage 04).

For every (case, structure) where the expert reference is non-empty, and every model that produced a
mask, we record:

  units      : Dice against the expert reference, reference volume, ground-truth-free plausibility features
  pairs      : Dice between every pair of models (symmetric, stored once with model_a < model_b)
  consensus  : Dice of each model against leave-one-out majority vote / leave-one-out STAPLE / all-model STAPLE

Nothing here is simulated: every number is computed from the real image, reference and model masks.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .datasets import Dataset
from .features import body_stats, plausibility_features
from .imaging import GridMismatchError, LabelSource, read_volume
from .metrics import dice, majority_vote, staple_consensus

log = logging.getLogger(__name__)


@dataclass
class CaseResult:
    units: list[dict]
    pairs: list[dict]
    consensus: list[dict]
    issues: list[dict]


def compute_case(ds: Dataset, case: str, sources: dict[str, LabelSource], target_mm: float) -> CaseResult:
    units: list[dict] = []
    pairs: list[dict] = []
    cons: list[dict] = []
    issues: list[dict] = []
    base = {"dataset": ds.key, "case_id": case}

    grid = ds.grid(case, target_mm)
    image = read_volume(ds.image_path(case), grid, np.float32)
    stats = body_stats(image, ds.modality)
    ref = ds.load_reference(case, grid)

    preds: dict[str, dict[str, np.ndarray | None]] = {}
    for m, src in sources.items():
        try:
            preds[m] = src.load(case, ds.structures, grid)
        except GridMismatchError as exc:
            issues.append({**base, "model": m, "structure": "*", "issue": f"grid_mismatch: {exc}"})
            preds[m] = {s: None for s in ds.structures}

    for s in ds.structures:
        r = ref.get(s)
        if r is None:
            issues.append({**base, "model": "", "structure": s, "issue": "reference_missing"})
            continue
        if not r.any():
            issues.append({**base, "model": "", "structure": s, "issue": "reference_empty"})
            continue
        avail: dict[str, np.ndarray] = {}
        for m in sources:
            p = preds[m].get(s)
            if p is None:
                issues.append({**base, "model": m, "structure": s, "issue": "prediction_missing"})
            else:
                avail[m] = p
        if not avail:
            continue
        ref_ml = float(r.sum()) * grid.voxel_ml
        for m, p in avail.items():
            row = {**base, "structure": s, "model": m, "dice_ref": dice(p, r),
                   "ref_vol_ml": ref_ml, "pred_vol_ml": float(p.sum()) * grid.voxel_ml}
            row.update(plausibility_features(p, image, grid.spacing, stats))
            units.append(row)

        names = sorted(avail)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pairs.append({**base, "structure": s, "model_a": a, "model_b": b,
                              "dice_ab": dice(avail[a], avail[b], both_empty=1.0)})

        staple_all = staple_consensus([avail[m] for m in names]) if len(names) >= 2 else None
        for m in names:
            others = [avail[o] for o in names if o != m]
            row = {**base, "structure": s, "model": m, "dice_majority_loo": np.nan,
                   "dice_staple_loo": np.nan, "dice_staple_all": np.nan}
            if others:
                row["dice_majority_loo"] = dice(avail[m], majority_vote(others), both_empty=1.0)
            if len(others) >= 2:
                row["dice_staple_loo"] = dice(avail[m], staple_consensus(others), both_empty=1.0)
            if staple_all is not None:
                row["dice_staple_all"] = dice(avail[m], staple_all, both_empty=1.0)
            cons.append(row)
    return CaseResult(units, pairs, cons, issues)


def cache_key(ds_key: str, models: list[str], structures: list[str], target_mm: float, sources_sig: str) -> str:
    payload = json.dumps([ds_key, sorted(models), sorted(structures), target_mm, sources_sig])
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def load_cached(path: Path) -> CaseResult | None:
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception:  # corrupt/partial cache file: recompute
        return None


def save_cached(path: Path, res: CaseResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb") as fh:
        pickle.dump(res, fh)
    tmp.replace(path)


def concat(results: list[CaseResult]) -> dict[str, pd.DataFrame]:
    return {
        "units": pd.DataFrame([r for res in results for r in res.units]),
        "pairs": pd.DataFrame([r for res in results for r in res.pairs]),
        "consensus": pd.DataFrame([r for res in results for r in res.consensus]),
        "issues": pd.DataFrame([r for res in results for r in res.issues]),
    }
