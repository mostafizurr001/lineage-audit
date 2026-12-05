"""Training-lineage graph of segmentation models.

Each model lists the training datasets it (reportedly) used. Datasets can be derived from other
datasets (e.g. pseudo-labels produced by a model trained on dataset X), so a dataset's *ancestry* is
the transitive closure of `derived_from`. Two models "overlap" to the extent that their training
ancestries intersect:

    overlap(a, b) = sum_{d in A∩B} w_d / sum_{d in A∪B} w_d      (weighted Jaccard; w_d = n_cases or 1)

A model compared with itself has overlap 1. The graph is a *documented claim*, not a measurement; see
configs/models.yaml for the verified/unverified status of each edge.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class LineageGraph:
    datasets: dict[str, dict[str, Any]]
    models: dict[str, dict[str, Any]]
    weight_mode: str = "weighted_jaccard"
    _anc_cache: dict[str, frozenset[str]] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ ancestry
    def ancestry(self, dataset: str) -> frozenset[str]:
        if dataset in self._anc_cache:
            return self._anc_cache[dataset]
        seen: set[str] = set()
        stack = [dataset]
        while stack:
            d = stack.pop()
            if d in seen:
                continue
            seen.add(d)
            if d not in self.datasets:
                log.warning("Training dataset '%s' is not declared under training_datasets; treated as a leaf.", d)
                continue
            stack.extend(self.datasets[d].get("derived_from", []) or [])
        out = frozenset(seen)
        self._anc_cache[dataset] = out
        return out

    def model_ancestry(self, model: str) -> frozenset[str]:
        entries = self.models[model].get("trained_on", []) or []
        anc: set[str] = set()
        for e in entries:
            anc |= self.ancestry(e["dataset"])
        return frozenset(anc)

    def _weight(self, dataset: str) -> float:
        if self.weight_mode == "binary":
            return 1.0
        n = (self.datasets.get(dataset) or {}).get("n_cases")
        if n is None:
            return 1.0
        return float(n)

    # ------------------------------------------------------------------ overlap
    def overlap(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        A, B = self.model_ancestry(a), self.model_ancestry(b)
        union = A | B
        if not union:
            return 0.0
        inter = A & B
        return sum(self._weight(d) for d in inter) / sum(self._weight(d) for d in union)

    def overlap_matrix(self) -> pd.DataFrame:
        names = list(self.models)
        return pd.DataFrame([[self.overlap(a, b) for b in names] for a in names], index=names, columns=names)

    # ------------------------------------------------------------------ contamination
    def is_contaminated(self, model: str, eval_dataset_key: str | None, eval_splits: list[str] | None) -> bool:
        """True if the model's documented training data include the evaluation data.

        `splits: unknown` is treated as contaminated (conservative). Otherwise contaminated iff one of the
        evaluation splits is among the splits used for training.
        """
        if eval_dataset_key is None:
            return False
        for e in self.models[model].get("trained_on", []) or []:
            if eval_dataset_key not in self.ancestry(e["dataset"]):
                continue
            if e["dataset"] != eval_dataset_key:
                return True  # trained on labels derived from the evaluation data
            splits = e.get("splits", "unknown")
            if splits == "unknown" or not eval_splits:
                return True
            if set(map(str, splits)) & set(map(str, eval_splits)):
                return True
        return False

    def unverified_edges(self) -> list[tuple[str, str, str]]:
        out = []
        for m, cfg in self.models.items():
            for e in cfg.get("trained_on", []) or []:
                if not e.get("verified", False):
                    out.append((m, e["dataset"], e.get("evidence", "")))
        return out


def build_graph(models_cfg: dict[str, Any], training_datasets: dict[str, Any], weight_mode: str) -> LineageGraph:
    if weight_mode not in {"weighted_jaccard", "binary"}:
        raise ValueError("lineage.weight_mode must be weighted_jaccard or binary")
    return LineageGraph(datasets=training_datasets, models=models_cfg, weight_mode=weight_mode)
