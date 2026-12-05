"""Stage 01: fetch real public datasets (integrity-checked).

  python scripts/01_download_data.py --dataset totalsegmentator_ct          # ~2 GB (test split only)
  python scripts/01_download_data.py --dataset amos_ct                       # CT cases only
  python scripts/01_download_data.py --dataset totalsegmentator_ct --full   # whole 23.6 GB archive + MD5 check
  python scripts/01_download_data.py --dataset mamamia                      # needs SYNAPSE_AUTH_TOKEN in .env
"""
import _bootstrap
from _bootstrap import fail

import argparse
import logging

from lineage_audit.config import get_paths, load_datasets
from lineage_audit.downloads import fetch_synapse, fetch_zenodo_dataset

log = logging.getLogger("download")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--full", action="store_true", help="download the whole archive and verify its MD5")
    ap.add_argument("--max-cases", type=int, default=None, help="fetch only the first N evaluation cases (smoke test)")
    args = ap.parse_args()

    cfgs = load_datasets(only_enabled=False)
    if args.dataset not in cfgs:
        fail(f"Unknown dataset '{args.dataset}'. Known: {', '.join(cfgs)}")
    cfg = cfgs[args.dataset]
    paths = get_paths()
    paths.ensure()
    kind = cfg["download"]["kind"]
    try:
        if kind == "zenodo_zip":
            out = fetch_zenodo_dataset(args.dataset, cfg, paths.data_dir, args.full, args.max_cases)
        elif kind == "synapse":
            out = fetch_synapse(cfg, paths.data_dir)
        else:
            fail(f"Unsupported download kind {kind}")
    except RuntimeError as exc:
        fail(str(exc))
    log.info("Done: %s  (license: %s)", out, cfg.get("license"))
    log.info("Next: python scripts/02_inspect_data.py --dataset %s", args.dataset)


if __name__ == "__main__":
    main()
