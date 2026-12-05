"""Configuration loading: YAML files in configs/ plus environment variables from .env."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
# LA_CONFIG_DIR lets tests/advanced users point at an alternative config folder.
CONFIG_DIR = Path(os.environ["LA_CONFIG_DIR"]).expanduser() if os.environ.get("LA_CONFIG_DIR") else ROOT / "configs"


class ConfigError(RuntimeError):
    """Raised for missing or inconsistent configuration (always with an actionable message)."""


@dataclass(frozen=True)
class Paths:
    root: Path
    data_dir: Path
    predictions_dir: Path
    results_dir: Path
    run_dir: Path

    def ensure(self) -> None:
        for p in (self.data_dir, self.predictions_dir, self.run_dir):
            p.mkdir(parents=True, exist_ok=True)


def _resolve(value: str) -> Path:
    p = Path(os.path.expandvars(value)).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_env() -> None:
    """Load .env (does not override variables already set in the shell)."""
    load_dotenv(ROOT / ".env", override=False)


def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.exists():
        raise ConfigError(f"Missing config file: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def config_hash() -> str:
    """Short hash of all config files; stored in outputs so results are tied to the exact settings."""
    h = hashlib.sha256()
    for f in sorted(CONFIG_DIR.glob("*.yaml")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def load_experiment() -> dict[str, Any]:
    load_env()
    return load_yaml("experiment.yaml")


def get_paths(experiment: dict[str, Any] | None = None) -> Paths:
    load_env()
    exp = experiment or load_yaml("experiment.yaml")
    data_dir = _resolve(os.environ.get("LA_DATA_DIR", "./data"))
    pred = _resolve(os.environ.get("LA_PREDICTIONS_DIR", str(data_dir / "predictions")))
    results = _resolve(os.environ.get("LA_RESULTS_DIR", "./results"))
    return Paths(ROOT, data_dir, pred, results, results / str(exp.get("run_name", "main")))


def load_datasets(only_enabled: bool = True) -> dict[str, dict[str, Any]]:
    cfg = load_yaml("datasets.yaml").get("datasets", {})
    return {k: v for k, v in cfg.items() if v.get("enabled", False) or not only_enabled}


def load_models(only_enabled: bool = True) -> dict[str, dict[str, Any]]:
    cfg = load_yaml("models.yaml").get("models", {})
    return {k: v for k, v in cfg.items() if v.get("enabled", False) or not only_enabled}


def load_training_datasets() -> dict[str, dict[str, Any]]:
    return load_yaml("models.yaml").get("training_datasets", {})


def env_int(name: str, default: int) -> int:
    load_env()
    try:
        return int(os.environ.get(name, default))
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an integer") from exc


def env_str(name: str, default: str = "") -> str:
    load_env()
    return os.environ.get(name, default)
