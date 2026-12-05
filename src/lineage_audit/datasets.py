"""Dataset adapters: case discovery, metadata, expert-reference access.

Everything is config-driven (configs/datasets.yaml). If the files on disk do not match the config, the
code raises `DataNotFoundError` with an explanation; it never substitutes placeholder or generated data.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .imaging import Grid, LabelSource, _first_existing, make_grid


class DataNotFoundError(RuntimeError):
    pass


def _normalise_case_id(value: Any, pad: int | None = None, prefix: str = "") -> str:
    s = str(value).strip()
    if pad and re.fullmatch(r"\d+(\.0+)?", s):
        s = str(int(float(s))).zfill(pad)
    return f"{prefix}{s}"


class Dataset:
    def __init__(self, key: str, cfg: dict[str, Any], data_dir: Path):
        self.key = key
        self.cfg = cfg
        self.modality = cfg["modality"]
        self.role = cfg.get("role", "multi_model")
        self.root = Path(data_dir) / cfg["root"]
        self.structures: list[str] = list(cfg["structures"])
        self.reference = LabelSource(cfg["reference"], self.root)
        self._cases: pd.DataFrame | None = None

    # ------------------------------------------------------------------ discovery
    def require_present(self) -> None:
        if not self.root.exists():
            raise DataNotFoundError(
                f"Dataset '{self.key}' not found at {self.root}. "
                f"Run: python scripts/01_download_data.py --dataset {self.key}"
            )

    def _discover(self) -> pd.DataFrame:
        self.require_present()
        d = self.cfg["discovery"]
        rx = re.compile(d["case_regex"])
        rows = []
        for pattern in d["globs"]:
            for p in sorted(self.root.glob(pattern)):
                rel = p.relative_to(self.root).as_posix()
                m = rx.search(rel)
                if not m:
                    continue
                row = {"case_id": m.group("case"), "rel_path": rel}
                for prefix, split in (d.get("path_split_map") or {}).items():
                    if rel.startswith(prefix):
                        row["split"] = split
                rows.append(row)
        if not rows:
            raise DataNotFoundError(
                f"No cases found for '{self.key}' under {self.root} with globs {d['globs']}. "
                "Check configs/datasets.yaml (python scripts/02_inspect_data.py shows what is on disk)."
            )
        df = pd.DataFrame(rows).drop_duplicates("case_id").reset_index(drop=True)
        if "numeric_id_range" in d:
            lo, hi = d["numeric_id_range"]
            ids = pd.to_numeric(df["case_id"], errors="coerce")
            df = df[(ids >= lo) & (ids <= hi)].reset_index(drop=True)
        return df

    def _metadata(self, cases: pd.DataFrame) -> pd.DataFrame:
        m = self.cfg.get("metadata")
        if not m:
            return cases
        path = self.root / m["file"]
        if not path.exists():
            raise DataNotFoundError(f"Metadata file missing: {path}")
        if path.suffix.lower() in {".xlsx", ".xls"}:
            meta = pd.read_excel(path, sheet_name=m.get("sheet", 0))
        else:
            meta = pd.read_csv(path, sep=m.get("sep", ","), encoding=m.get("encoding", "utf-8"))
        idcol = m["case_id_column"]
        if idcol not in meta.columns:
            raise DataNotFoundError(
                f"Metadata column '{idcol}' not in {path.name}. Columns present: {list(meta.columns)}"
            )
        missing = [v for v in m["columns"].values() if v not in meta.columns]
        if missing:
            raise DataNotFoundError(f"Metadata columns {missing} not in {path.name}. Present: {list(meta.columns)}")
        meta = meta.rename(columns={v: k for k, v in m["columns"].items()})
        meta["case_id"] = meta[idcol].map(
            lambda v: _normalise_case_id(v, m.get("case_id_pad"), m.get("case_id_prefix", ""))
        )
        keep = ["case_id", *m["columns"].keys()]
        meta = meta[keep].drop_duplicates("case_id")
        cases = cases.drop(columns=[c for c in meta.columns if c != "case_id" and c in cases.columns])
        return cases.merge(meta, on="case_id", how="left")

    def cases(self) -> pd.DataFrame:
        """All discovered cases with metadata (no evaluation filter applied)."""
        if self._cases is None:
            self._cases = self._metadata(self._discover())
        return self._cases.copy()

    def eval_cases(self, max_cases: int | None = None, seed: int = 0) -> pd.DataFrame:
        df = self.cases()
        f = self.cfg.get("eval_filter")
        if f:
            col = f["column"]
            if col not in df.columns:
                raise DataNotFoundError(f"eval_filter column '{col}' missing for '{self.key}'. Present: {list(df.columns)}")
            df = df[df[col].astype(str).isin([str(v) for v in f["values"]])]
        df = df.sort_values("case_id").reset_index(drop=True)
        if df.empty:
            raise DataNotFoundError(f"No evaluation cases left for '{self.key}' after eval_filter {f}.")
        if max_cases and len(df) > max_cases:
            idx = np.random.RandomState(seed).choice(len(df), size=max_cases, replace=False)
            df = df.iloc[np.sort(idx)].reset_index(drop=True)
        return df

    # ------------------------------------------------------------------ per-case access
    def image_path(self, case: str) -> Path:
        p = _first_existing(self.cfg["image_templates"], self.root, case=case)
        if p is None:
            raise DataNotFoundError(f"Image for case {case} not found in {self.root}")
        return p

    def grid(self, case: str, target_mm: float) -> Grid:
        return make_grid(self.image_path(case), target_mm)

    def load_reference(self, case: str, grid: Grid) -> dict[str, np.ndarray | None]:
        return self.reference.load(case, self.structures, grid)
