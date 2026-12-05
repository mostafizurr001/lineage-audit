"""End-to-end WIRING test of stages 04-06 on a tiny throw-away volume set.

IMPORTANT: this builds small geometric volumes in a pytest temp directory purely to prove that the code
paths (I/O -> per-case metrics -> scores -> cross-fitting -> evaluation) run and are internally consistent.
Nothing from here is ever written to results/, and no conclusion about real models is drawn from it.
Real experiments only read the public datasets listed in configs/datasets.yaml.
"""
import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lineage_audit.datasets import DataNotFoundError, Dataset
from lineage_audit.config import load_models
from lineage_audit.evaluate import decide, evaluate_dataset, method_columns, oof_col
from lineage_audit.imaging import Grid, LabelSource
from lineage_audit.lineage import LineageGraph
from lineage_audit.pipeline import compute_case, concat
from lineage_audit.scoring import FEATURE_SETS, assign_folds, build_audit_frame, crossfit

SHAPE = (36, 36, 36)
STRUCTS = ["organ_a", "organ_b"]


def _save(arr, path, dtype=np.float32):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr.astype(dtype), np.eye(4)), str(path))


def _ball(center, r):
    g = np.indices(SHAPE).transpose(1, 2, 3, 0)
    return ((g - np.array(center)) ** 2).sum(-1) <= r ** 2


def test_cads_task_551_multilabel_output_config(tmp_path):
    output = load_models(only_enabled=False)["cads"]["output"]
    labels = np.zeros((4, 4, 4), dtype=np.uint8)
    labels[:2, :, :] = 5
    labels[2:, :, :] = 8
    path = tmp_path / "s0450" / "out" / "s0450" / "s0450_part_551.nii.gz"
    _save(labels, path, dtype=np.uint8)

    source = LabelSource(output, tmp_path)
    assert source.exists("s0450")
    masks = source.load("s0450", ["liver", "inferior_vena_cava", "esophagus"],
                        Grid((1, 1, 1), (1.0, 1.0, 1.0), (4, 4, 4)))
    assert masks["liver"] is not None and masks["liver"].sum() == 32
    assert masks["inferior_vena_cava"] is not None and masks["inferior_vena_cava"].sum() == 32
    assert masks["esophagus"] is None


@pytest.fixture()
def toy(tmp_path):
    rng = np.random.RandomState(3)
    ds_root = tmp_path / "data" / "toy"
    pred_root = tmp_path / "preds"
    cases = [f"c{i:02d}" for i in range(24)]
    for i, c in enumerate(cases):
        img = np.full(SHAPE, -1000.0, np.float32)
        img[3:33, 3:33, 3:33] = 30 + rng.randn(30, 30, 30)
        refs = {"organ_a": _ball((12, 18, 18), 6), "organ_b": _ball((25, 18, 18), 5)}
        for s, m in refs.items():
            img[m] = 90.0
        _save(img, ds_root / c / "ct.nii.gz")
        for s, m in refs.items():
            _save(m, ds_root / c / "segmentations" / f"{s}.nii.gz", np.uint8)
        for k, model in enumerate(["m1", "m2", "m3"]):
            for s, m in refs.items():
                shift = int(rng.randint(0, 4)) if (i + k) % 3 == 0 else 0
                p = np.roll(m, shift, axis=0)
                _save(p, pred_root / model / "toy" / c / f"{s}.nii.gz", np.uint8)
    cfg = {
        "modality": "ct", "role": "multi_model", "root": "toy",
        "discovery": {"globs": ["c*/ct.nii.gz"], "case_regex": r"^(?P<case>c\d+)/ct\.nii\.gz$"},
        "image_templates": ["{case}/ct.nii.gz"],
        "reference": {"format": "per_structure_dir", "path_templates": ["{case}/segmentations/{structure}.nii.gz"]},
        "metadata": None, "eval_filter": None, "structures": STRUCTS,
    }
    ds = Dataset("toy", cfg, tmp_path / "data")
    sources = {m: LabelSource({"format": "per_structure_dir", "path_templates": ["{case}/{structure}.nii.gz"]}, pred_root / m / "toy")
               for m in ["m1", "m2", "m3"]}
    return ds, sources, cases


def _graph():
    return LineageGraph(
        {"X": {"n_cases": 10, "derived_from": []}, "Y": {"n_cases": 10, "derived_from": []}},
        {"m1": {"trained_on": [{"dataset": "X", "splits": ["train"]}]},
         "m2": {"trained_on": [{"dataset": "X", "splits": ["train"]}]},
         "m3": {"trained_on": [{"dataset": "Y", "splits": ["train"]}]}})


def test_pipeline_runs_and_is_consistent(toy):
    ds, sources, cases = toy
    results = [compute_case(ds, c, sources, 1.0) for c in cases]
    t = concat(results)
    units, pairs, cons = t["units"], t["pairs"], t["consensus"]
    assert len(units) == 24 * 2 * 3 and len(pairs) == 24 * 2 * 3 and len(cons) == len(units)
    assert units["dice_ref"].between(0, 1).all()
    # perfect predictions have Dice 1 against the reference they equal
    assert (units["dice_ref"] == 1.0).any()

    df = build_audit_frame(units, pairs, cons, _graph(), independence_threshold=0.2)
    for col in ["risk_consensus", "risk_majority", "risk_staple_loo", "risk_staple_all", "risk_lineage", "risk_indep", "risk_shared"]:
        assert col in df and df[col].notna().any(), col
    # m1 vs m2 share lineage; m3 is independent of both
    row = df[(df.model == "m1")].iloc[0]
    assert row["n_shared"] == 1 and row["n_indep"] == 1

    # risk_consensus must equal 1 - mean pairwise dice computed independently
    r = df[(df.case_id == "c00") & (df.structure == "organ_a") & (df.model == "m1")].iloc[0]
    pw = pairs[(pairs.case_id == "c00") & (pairs.structure == "organ_a")]
    d = pw[(pw.model_a == "m1") | (pw.model_b == "m1")]["dice_ab"].mean()
    assert r["risk_consensus"] == pytest.approx(1 - d)

    # cross-fit and evaluate
    df = df.reset_index(drop=True)
    y = (df["dice_ref"] < 0.95).astype(int)
    assert 0 < y.sum() < len(y)
    folds = assign_folds(df.assign(fold_group=df["case_id"]), "fold_group", 4, 0)
    assert set(folds.unique()) == {0, 1, 2, 3}
    for name, feats in FEATURE_SETS.items():
        df[oof_col(name, 0.95)] = crossfit(df, feats, y, "grouped_kfold", folds, 1.0, 0)
        assert df[oof_col(name, 0.95)].notna().all()
        # out-of-fold: no case's prediction may come from a model trained on that case
        assert folds.groupby(df["case_id"]).nunique().max() == 1

    exp = {"min_positives": 2, "review_budget": 0.1, "bootstrap": {"n": 50, "ci": 0.95}, "seed": 1,
           "decision": {"min_datasets_total": 3, "min_datasets_supported": 2}}
    res = evaluate_dataset(df, 0.95, method_columns(df, 0.95), exp, with_ci=True)
    assert res["evaluable"] and "risk_lineage" in res["metrics"] and res["paired"]
    v = decide({"toy": {**res, "lineage_evaluable": True}}, "MAIN: learned_lineage vs best non-lineage", exp)
    assert v["verdict"] in {"INCONCLUSIVE", "SUPPORTED", "NOT SUPPORTED"}
    assert v["n_evaluable_datasets"] <= 1 and v["verdict"] != "SUPPORTED"  # one dataset can never satisfy a 2-dataset rule


def test_grid_mismatch_and_missing_data_fail_loudly(toy, tmp_path):
    ds, sources, cases = toy
    bad = nib.Nifti1Image(np.zeros((20, 20, 20), np.uint8), np.eye(4))
    p = tmp_path / "preds" / "m1" / "toy" / "c00" / "organ_a.nii.gz"
    nib.save(bad, str(p))
    res = compute_case(ds, "c00", sources, 1.0)
    assert any("grid_mismatch" in i["issue"] for i in res.issues)
    missing = Dataset("toy", ds.cfg, tmp_path / "nowhere")
    with pytest.raises(DataNotFoundError):
        missing.cases()
