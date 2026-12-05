"""Stage 00: check that the machine can run the pipeline. Changes nothing."""
import _bootstrap  # noqa: F401  (must be first)

import importlib
import shutil
import subprocess
import sys

from lineage_audit.config import get_paths, load_datasets, load_env, load_models, env_str
from lineage_audit.models import requirements_unmet

REQUIRED = ["numpy", "scipy", "pandas", "sklearn", "nibabel", "SimpleITK", "yaml", "dotenv", "joblib",
            "tqdm", "matplotlib", "openpyxl", "requests", "remotezip", "synapseclient"]


def main() -> int:
    load_env()
    ok = True
    print(f"Python {sys.version.split()[0]}")
    for mod in REQUIRED:
        try:
            m = importlib.import_module(mod)
            print(f"  [ok]   {mod} {getattr(m, '__version__', '')}")
        except ImportError:
            ok = False
            print(f"  [MISS] {mod}   -> pip install -r requirements.txt")

    paths = get_paths()
    paths.ensure()
    free_gb = shutil.disk_usage(paths.data_dir).free / 1e9
    print(f"\nData dir: {paths.data_dir}  (free {free_gb:.0f} GB)")
    print(f"Predictions dir: {paths.predictions_dir}\nResults dir: {paths.run_dir}")
    if free_gb < 30:
        print("  [WARN] < 30 GB free: the default partial download needs ~10 GB; --full needs ~50 GB per dataset.")

    print("\nDatasets enabled:", ", ".join(load_datasets()) or "none")
    try:
        import torch  # type: ignore

        print(f"\nPyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
        if not torch.cuda.is_available() and env_str("LA_DEVICE", "cpu") != "cpu":
            print("  [WARN] LA_DEVICE is not 'cpu' but no CUDA device was found.")
    except ImportError:
        print("\nPyTorch not installed (only needed to RUN segmentation models; see requirements-models.txt).")

    print("\nModels enabled in configs/models.yaml:")
    runnable = 0
    for name, cfg in load_models().items():
        problems = requirements_unmet(cfg)
        if problems:
            print(f"  [NOT RUNNABLE] {name}: " + "; ".join(problems))
        else:
            runnable += 1
            print(f"  [ok]   {name}")
            if name == "totalsegmentator":
                try:
                    helptxt = subprocess.run(["TotalSegmentator", "--help"], capture_output=True, text=True, timeout=120).stdout
                    flags = ["-i", "-o", "-d", "-rs"]
                    miss = [f for f in flags if f not in helptxt]
                    print("         flags " + ("all present" if not miss else f"NOT FOUND in --help: {miss} -> edit configs/models.yaml"))
                except Exception as exc:  # noqa: BLE001
                    print(f"         could not run TotalSegmentator --help: {exc}")
    print(f"\n{runnable} runnable model(s). The lineage analysis needs >= 3 models with at least one lineage-independent pair"
          " (or precomputed predictions placed under the predictions dir, see README).")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
