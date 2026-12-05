"""Overlap metrics and label-fusion baselines on binary masks."""
from __future__ import annotations

import numpy as np


def dice(a: np.ndarray, b: np.ndarray, both_empty: float = np.nan) -> float:
    """Dice coefficient. `both_empty` is returned when neither mask has foreground."""
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return both_empty
    return 2.0 * float(np.logical_and(a, b).sum()) / (sa + sb)


def majority_vote(masks: list[np.ndarray]) -> np.ndarray:
    """Voxel is foreground when strictly more than half of the masks mark it."""
    if not masks:
        raise ValueError("majority_vote needs at least one mask")
    stack = np.stack([m.astype(np.uint8) for m in masks], axis=0)
    return stack.sum(axis=0) * 2 > len(masks)


def union_bbox(masks: list[np.ndarray], margin: int = 2) -> tuple[slice, slice, slice] | None:
    """Bounding box (with margin) containing all foreground of all masks; None if all empty."""
    any_fg = np.zeros(masks[0].shape, dtype=bool)
    for m in masks:
        any_fg |= m
    if not any_fg.any():
        return None
    idx = np.where(any_fg)
    sl = []
    for ax in range(3):
        lo = max(int(idx[ax].min()) - margin, 0)
        hi = min(int(idx[ax].max()) + 1 + margin, any_fg.shape[ax])
        sl.append(slice(lo, hi))
    return tuple(sl)  # type: ignore[return-value]


def staple_consensus(masks: list[np.ndarray]) -> np.ndarray:
    """STAPLE consensus (Warfield et al. 2004) via SimpleITK, thresholded at 0.5.

    Runs on the union bounding box only. With <2 masks the single mask is returned unchanged.
    """
    import SimpleITK as sitk

    if len(masks) == 0:
        raise ValueError("staple_consensus needs at least one mask")
    if len(masks) == 1:
        return masks[0].copy()
    box = union_bbox(masks)
    out = np.zeros(masks[0].shape, dtype=bool)
    if box is None:
        return out
    imgs = [sitk.GetImageFromArray(m[box].astype(np.uint8)) for m in masks]
    prob = sitk.GetArrayFromImage(sitk.STAPLE(imgs, 1.0))
    out[box] = prob > 0.5
    return out
