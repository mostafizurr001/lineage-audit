"""Unit tests of the mathematical building blocks.

NOTE: the tiny arrays in these tests exist only to check that functions compute what they claim
(e.g. Dice of two known overlapping boxes). They are never used by the pipeline and produce no results.
"""
import numpy as np
import pytest

from lineage_audit.features import body_stats, plausibility_features
from lineage_audit.lineage import LineageGraph
from lineage_audit.metrics import dice, majority_vote, staple_consensus
from lineage_audit.stats import (auroc, benjamini_hochberg, cluster_bootstrap, expected_calibration_error,
                                 recall_at_budget)


def box(shape, lo, hi):
    m = np.zeros(shape, dtype=bool)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return m


def test_dice_known_values():
    a = box((10, 10, 10), (0, 0, 0), (4, 4, 4))  # 64 voxels
    b = box((10, 10, 10), (2, 0, 0), (6, 4, 4))  # 64 voxels, overlap 32
    assert dice(a, a) == pytest.approx(1.0)
    assert dice(a, b) == pytest.approx(2 * 32 / 128)
    assert dice(a, ~a & box((10, 10, 10), (0, 0, 0), (10, 10, 10))) == 0.0


def test_dice_empty_conventions():
    z = np.zeros((4, 4, 4), bool)
    assert np.isnan(dice(z, z))
    assert dice(z, z, both_empty=1.0) == 1.0
    assert dice(z, box((4, 4, 4), (0, 0, 0), (2, 2, 2))) == 0.0


def test_majority_vote_strict():
    s = (6, 6, 6)
    a, b, c = box(s, (0, 0, 0), (3, 3, 3)), box(s, (0, 0, 0), (3, 3, 3)), box(s, (3, 3, 3), (6, 6, 6))
    mv = majority_vote([a, b, c])
    assert mv.sum() == 27 and mv[0, 0, 0] and not mv[5, 5, 5]
    # two voters: strict majority means both must agree
    assert majority_vote([a, c]).sum() == 0


def test_staple_identical_and_single():
    a = box((12, 12, 12), (2, 2, 2), (9, 9, 9))
    assert np.array_equal(staple_consensus([a, a, a]), a)
    assert np.array_equal(staple_consensus([a]), a)
    assert staple_consensus([np.zeros_like(a)] * 3).sum() == 0


def test_auroc_properties():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert np.isnan(auroc(np.zeros(4), np.arange(4)))


def test_recall_at_budget_and_ece():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.1, 0.2, 0.8, 0.3, 0.1, 0.0, 0.1, 0.2, 0.1])
    assert recall_at_budget(y, s, 0.2) == 1.0
    assert recall_at_budget(y, s, 0.1) == 0.5
    assert expected_calibration_error(np.array([1, 1, 0, 0]), np.array([1.0, 1.0, 0.0, 0.0])) == 0.0


def test_benjamini_hochberg_reference_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    rej, q = benjamini_hochberg(p, 0.05)
    assert rej.sum() == 2  # standard textbook example
    assert q[0] == pytest.approx(0.01)
    assert np.all(np.diff(q) >= -1e-12)
    rej_nan, _ = benjamini_hochberg(np.array([0.001, np.nan]), 0.05)
    assert rej_nan.tolist() == [True, False]


def test_cluster_bootstrap_ci_contains_estimate_and_is_paired():
    rng = np.random.RandomState(0)
    n = 300
    clusters = np.repeat(np.arange(60), 5)
    y = rng.rand(n) < 0.3
    good = y + rng.randn(n) * 0.5
    bad = rng.randn(n)
    res = cluster_bootstrap(y, {"good": good, "bad": bad}, clusters, auroc, 300, 1)
    assert res["good"]["lo"] <= res["good"]["est"] <= res["good"]["hi"]
    d = res["good - bad"]
    assert d["lo"] > 0 and d["est"] > 0


def test_features_cube():
    img = np.full((30, 30, 30), -1000.0, np.float32)
    img[3:27, 3:27, 3:27] = 40.0        # "body"
    mask = box(img.shape, (10, 10, 10), (20, 20, 20))
    img[mask] = 100.0
    st = body_stats(img, "ct")
    f = plausibility_features(mask, img, (1.0, 1.0, 1.0), st)
    assert f["f_n_cc"] == 1 and f["f_lcc_frac"] == 1.0 and f["f_empty"] == 0.0
    assert f["f_sphericity"] == pytest.approx((np.pi / 6) ** (1 / 3), rel=1e-6)
    assert f["f_fill"] == pytest.approx(1.0)
    assert f["f_log_vol"] == pytest.approx(np.log1p(1000 / 1000.0))
    two = mask | box(img.shape, (22, 22, 22), (24, 24, 24))
    assert plausibility_features(two, img, (1.0, 1.0, 1.0), st)["f_n_cc"] == 2
    assert plausibility_features(np.zeros_like(mask), img, (1.0, 1.0, 1.0), st)["f_empty"] == 1.0


def _graph(weight_mode="weighted_jaccard"):
    datasets = {
        "A": {"n_cases": 100, "derived_from": []},
        "B": {"n_cases": 300, "derived_from": []},
        "A_refined": {"n_cases": None, "derived_from": ["A"]},
    }
    models = {
        "m1": {"trained_on": [{"dataset": "A", "splits": ["train"]}]},
        "m2": {"trained_on": [{"dataset": "A", "splits": ["train"]}, {"dataset": "B", "splits": "unknown"}]},
        "m3": {"trained_on": [{"dataset": "B", "splits": ["train"]}]},
        "m4": {"trained_on": [{"dataset": "A_refined", "splits": "unknown"}]},
        "m5": {"trained_on": []},
    }
    return LineageGraph(datasets, models, weight_mode)


def test_overlap_weighted_jaccard_and_ancestry():
    g = _graph()
    assert g.overlap("m1", "m1") == 1.0
    assert g.overlap("m1", "m2") == pytest.approx(100 / 400)
    assert g.overlap("m1", "m3") == 0.0
    assert g.overlap("m2", "m3") == pytest.approx(300 / 400)
    assert g.overlap("m1", "m5") == 0.0
    # label ancestry: m4 trained on labels derived from A shares A with m1
    assert "A" in g.model_ancestry("m4") and g.overlap("m1", "m4") > 0
    assert _graph("binary").overlap("m1", "m2") == pytest.approx(1 / 2)


def test_contamination_rules():
    g = _graph()
    assert g.is_contaminated("m1", "A", ["train"]) is True
    assert g.is_contaminated("m1", "A", ["test"]) is False       # documented splits exclude the eval split
    assert g.is_contaminated("m2", "B", ["test"]) is True         # splits unknown => conservative
    assert g.is_contaminated("m4", "A", ["test"]) is True         # trained on labels derived from A
    assert g.is_contaminated("m3", "A", ["test"]) is False
    assert g.is_contaminated("m5", None, None) is False
