"""Ground-truth-free plausibility features of one predicted structure mask.

Only the image and the predicted mask are used (never the expert reference), so these features are
available at deployment time. All features are computed on the decimated grid.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

FEATURE_NAMES = [
    "f_log_vol",      # log(1 + volume in ml)
    "f_n_cc",         # number of 26-connected components
    "f_lcc_frac",     # fraction of the mask in its largest component
    "f_sphericity",   # pi^(1/3) (6V)^(2/3) / A, from voxel-face area (rougher/fragmented -> lower)
    "f_fill",         # mask volume / bounding-box volume
    "f_int_mean",     # mean intensity inside, relative to body robust scale (see body_stats)
    "f_int_std",      # intensity std inside, relative to body robust scale
    "f_cz", "f_cy", "f_cx",  # centroid relative to body bounding box, in [0, 1]
    "f_empty",        # 1 if the predicted mask is empty
]

_STRUCT26 = np.ones((3, 3, 3), dtype=bool)


def body_stats(image: np.ndarray, modality: str) -> dict:
    """Robust image statistics and the body bounding box (used to normalise intensities/positions)."""
    img = image.astype(np.float32)
    if modality == "ct":
        body = img > -300.0
    else:
        thr = 0.1 * float(np.percentile(img, 99))
        body = img > thr
    if body.sum() < 100:
        body = np.ones_like(body, dtype=bool)
    vals = img[body]
    p10, p50, p90 = np.percentile(vals, [10, 50, 90])
    scale = max(float(p90 - p10), 1e-6)
    idx = np.where(body)
    bbox = [(int(idx[a].min()), int(idx[a].max()) + 1) for a in range(3)]
    return {"median": float(p50), "scale": scale, "bbox": bbox}


def plausibility_features(mask: np.ndarray, image: np.ndarray, spacing: tuple[float, float, float], stats: dict) -> dict:
    out = {k: np.nan for k in FEATURE_NAMES}
    n = int(mask.sum())
    if n == 0:
        out["f_empty"] = 1.0
        out["f_log_vol"] = 0.0
        out["f_n_cc"] = 0.0
        return out

    voxel_mm3 = float(np.prod(spacing))
    vol_ml = n * voxel_mm3 / 1000.0
    out["f_empty"] = 0.0
    out["f_log_vol"] = float(np.log1p(vol_ml))

    lab, ncc = ndi.label(mask, structure=_STRUCT26)
    sizes = np.bincount(lab.ravel())[1:]
    out["f_n_cc"] = float(ncc)
    out["f_lcc_frac"] = float(sizes.max() / n)

    # area of exposed faces in mm^2 (anisotropic voxels: weight each axis by the face area it exposes)
    m = np.pad(mask, 1).astype(np.int8)
    area = 0.0
    for ax in range(3):
        other = [spacing[i] for i in range(3) if i != ax]
        area += float(np.abs(np.diff(m, axis=ax)).sum()) * other[0] * other[1]
    vol_mm3 = n * voxel_mm3
    out["f_sphericity"] = float(np.pi ** (1 / 3) * (6 * vol_mm3) ** (2 / 3) / area) if area > 0 else np.nan

    idx = np.where(mask)
    box_vox = 1
    for a in range(3):
        box_vox *= int(idx[a].max() - idx[a].min() + 1)
    out["f_fill"] = float(n / box_vox)

    vals = image[mask].astype(np.float32)
    out["f_int_mean"] = float((vals.mean() - stats["median"]) / stats["scale"])
    out["f_int_std"] = float(vals.std() / stats["scale"])

    for name, a in zip(("f_cz", "f_cy", "f_cx"), (2, 1, 0)):
        lo, hi = stats["bbox"][a]
        c = float(idx[a].mean())
        out[name] = float(np.clip((c - lo) / max(hi - lo, 1), -0.5, 1.5))
    return out
