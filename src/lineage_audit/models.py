"""Running segmentation models and reading their outputs through a uniform interface.

A model is described in configs/models.yaml by a command template and an `output` spec (format + path
templates). Predictions always live under  $LA_PREDICTIONS_DIR/<model>/<dataset>/<case>/  and are read
back through `LabelSource`, so no model-specific parsing leaks into the analysis code.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .config import Paths, env_str
from .imaging import LabelSource


def applies_to(model_cfg: dict[str, Any], dataset_key: str) -> bool:
    return model_cfg.get("dataset") in (None, dataset_key)


def pred_root(paths: Paths, model: str, dataset_key: str) -> Path:
    return paths.predictions_dir / model / dataset_key


def prediction_source(model: str, cfg: dict[str, Any], dataset, paths: Paths) -> LabelSource:
    root = dataset.root if cfg.get("source") == "dataset_files" else pred_root(paths, model, dataset.key)
    return LabelSource(cfg["output"], root)


def requirements_unmet(cfg: dict[str, Any]) -> list[str]:
    """Human-readable list of what is missing for this model to run (empty = runnable)."""
    problems: list[str] = []
    if cfg.get("source") == "dataset_files":
        return problems
    cmd = cfg.get("command")
    if not cmd:
        return ["no command configured (template only)"]
    for var in cfg.get("requires_env", []) or []:
        if not env_str(var):
            problems.append(f"environment variable {var} is empty (set it in .env)")
    exe = cmd[0]
    if exe not in {"python", "python3"} and shutil.which(exe) is None:
        problems.append(f"executable '{exe}' not on PATH (see requirements-models.txt)")
    return problems


def _expand_token(tok: str, ctx: dict[str, Any]) -> list[str]:
    if tok == "{structures}":
        return list(ctx["structures"])
    while "{env:" in tok:
        start = tok.index("{env:")
        end = tok.index("}", start)
        name = tok[start + 5 : end]
        tok = tok[:start] + env_str(name) + tok[end + 1 :]
    return [tok.format(**{k: v for k, v in ctx.items() if k != "structures"})]


def expand_command(cmd: list[str], ctx: dict[str, Any], extra_by_device: dict[str, list[str]] | None, device: str) -> list[str]:
    out: list[str] = []
    for tok in cmd:
        out.extend(_expand_token(str(tok), ctx))
    if extra_by_device:
        out.extend(extra_by_device.get(device, []))
    return out


def _stage_input(image: Path, stage_dir: Path, filename: str) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    target = stage_dir / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        return
    try:
        os.symlink(image.resolve(), target)
    except (OSError, NotImplementedError):
        shutil.copy2(image, target)


def run_model_on_case(model: str, cfg: dict[str, Any], dataset, case: str, paths: Paths, device: str,
                      structures: list[str], log_path: Path | None = None) -> dict[str, Any]:
    """Run one model on one case. Returns a log row; raises nothing for model failures."""
    out_dir = pred_root(paths, model, dataset.key) / case
    out_dir.mkdir(parents=True, exist_ok=True)
    image = dataset.image_path(case)
    ctx: dict[str, Any] = {"image": str(image), "output_dir": str(out_dir), "device": device, "case": case,
                           "structures": structures, "stage_dir": str(out_dir)}
    stage = cfg.get("stage_input")
    if stage:
        stage_dir = out_dir / stage["dir"]
        _stage_input(image, stage_dir, stage["filename"].format(case=case))
        ctx["stage_dir"] = str(stage_dir)
    cmd = expand_command(cfg["command"], ctx, cfg.get("extra_args_by_device"), device)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    row = {"model": model, "dataset": dataset.key, "case_id": case, "returncode": proc.returncode,
           "seconds": round(time.time() - t0, 1), "cmd": " ".join(cmd)}
    if proc.returncode != 0:
        row["stderr_tail"] = proc.stderr[-600:]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        (log_path.parent / f"{model}_{dataset.key}_{case}.log").write_text(proc.stdout[-4000:] + "\n--- stderr ---\n" + proc.stderr[-4000:])
    return row


def tree(path: Path, max_entries: int = 60) -> list[str]:
    """Directory listing used by the probe command to discover a model's real output layout."""
    out: list[str] = []
    for p in sorted(path.rglob("*")):
        out.append(p.relative_to(path).as_posix() + ("/" if p.is_dir() else ""))
        if len(out) >= max_entries:
            out.append("... (truncated)")
            break
    return out
