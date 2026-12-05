"""NIfTI I/O on a common decimated grid, plus the LabelSource abstraction.

A `LabelSource` reads binary structure masks from any of three on-disk formats, for both expert
references and model predictions, so the rest of the code never needs to know where a mask came from:

  per_structure_dir : one binary file per structure           (TotalSegmentator reference/output)
  multilabel_file   : one integer label volume + label_map    (AMOS reference, MOOSE output)
  binary_file       : a single binary mask for one structure  (e.g. tumour masks)
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np


class GridMismatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Grid:
    """Decimation step per axis and the effective voxel size after decimation (mm)."""

    step: tuple[int, int, int]
    spacing: tuple[float, float, float]
    shape: tuple[int, int, int]  # decimated shape

    @property
    def voxel_ml(self) -> float:
        return float(np.prod(self.spacing)) / 1000.0


def make_grid(image_path: Path, target_mm: float) -> Grid:
    img = nib.load(str(image_path))
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    shape = tuple(int(s) for s in img.shape[:3])
    step = tuple(max(1, int(round(target_mm / z))) for z in zooms)
    eff = tuple(z * s for z, s in zip(zooms, step))
    dec_shape = tuple(int(np.ceil(n / s)) for n, s in zip(shape, step))
    return Grid(step=step, spacing=eff, shape=dec_shape)  # type: ignore[arg-type]


def read_volume(path: Path, grid: Grid, dtype=None) -> np.ndarray:
    """Read a NIfTI and decimate it onto `grid`. Raises GridMismatchError if the shape disagrees."""
    img = nib.load(str(path))
    shape = tuple(int(s) for s in img.shape[:3])
    expected = tuple(int(np.ceil(n / s)) for n, s in zip(shape, grid.step))
    if expected != grid.shape:
        raise GridMismatchError(
            f"{path}: shape {shape} decimates to {expected}, but the image grid is {grid.shape}. "
            "Masks must be in the native space of the CT/MR image."
        )
    arr = np.asanyarray(img.dataobj)
    if arr.ndim == 4:
        arr = arr[..., 0]
    arr = arr[:: grid.step[0], :: grid.step[1], :: grid.step[2]]
    return arr.astype(dtype) if dtype is not None else arr


def _first_existing(templates: Iterable[str], root: Path, **fmt: str) -> Path | None:
    """First template (supports `*` and `**` globs) that matches an existing file."""
    for t in templates:
        pattern = str(root / t.format(**fmt))
        if any(ch in pattern for ch in "*?["):
            hits = sorted(glob.glob(pattern, recursive=True))
            if hits:
                return Path(hits[0])
        elif os.path.exists(pattern):
            return Path(pattern)
    return None


class LabelSource:
    """Reads binary masks for one case. Returns None for structures that cannot be found."""

    def __init__(self, spec: dict[str, Any], root: Path):
        self.format = spec["format"]
        if self.format not in {"per_structure_dir", "multilabel_file", "binary_file"}:
            raise ValueError(f"Unknown label format: {self.format}")
        self.templates = list(spec["path_templates"])
        self.label_map: dict[str, int] = dict(spec.get("label_map", {}) or {})
        self.single_structure: str | None = spec.get("structure")
        self.root = Path(root)

    def exists(self, case: str) -> bool:
        probe = {"case": case, "structure": self.single_structure or "x"}
        if self.format == "per_structure_dir":
            return _first_existing([t.replace("{structure}", "*") for t in self.templates], self.root, case=case) is not None
        return _first_existing(self.templates, self.root, **probe) is not None

    def load(self, case: str, structures: Iterable[str], grid: Grid) -> dict[str, np.ndarray | None]:
        out: dict[str, np.ndarray | None] = {}
        structures = list(structures)
        if self.format == "per_structure_dir":
            for s in structures:
                p = _first_existing(self.templates, self.root, case=case, structure=s)
                out[s] = None if p is None else read_volume(p, grid) > 0
        elif self.format == "binary_file":
            p = _first_existing(self.templates, self.root, case=case, structure=self.single_structure or "")
            for s in structures:
                out[s] = read_volume(p, grid) > 0 if (p is not None and s == self.single_structure) else None
        else:  # multilabel_file
            p = _first_existing(self.templates, self.root, case=case, structure="")
            if p is None:
                return {s: None for s in structures}
            lab = np.rint(read_volume(p, grid)).astype(np.int32)
            for s in structures:
                out[s] = (lab == self.label_map[s]) if s in self.label_map else None
        return out


def save_nifti_like(array: np.ndarray, reference_path: Path, out_path: Path) -> None:
    """Write a mask with the affine/header of a reference image (used by the model runner/tests)."""
    ref = nib.load(str(reference_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array.astype(np.uint8), ref.affine), str(out_path))
