"""Fetching the real public datasets, with integrity checks.

TotalSegmentator (Zenodo 10047292) and AMOS (Zenodo 7155725) are large zip archives. Zenodo supports HTTP
range requests, so by default only the members needed for the evaluation (meta.csv + test split for
TotalSegmentator; CT ids <= 500 for AMOS) are fetched through `remotezip`, which avoids 48 GB of downloads.
`--full` downloads the entire archive (resumable) and verifies its MD5 against the value published by Zenodo.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

log = logging.getLogger(__name__)


def md5_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download_resumable(url: str, dest: Path, expected_size: int | None = None) -> None:
    """Resumable HTTP download (uses Range if a partial file exists)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:  # already complete
            return
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0)) + have
        mode = "ab" if have and r.status_code == 206 else "wb"
        if mode == "wb":
            have = 0
        with open(dest, mode) as fh, tqdm(total=total or expected_size, initial=have, unit="B", unit_scale=True,
                                          desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                bar.update(len(chunk))


def _extract_members(zf, members: list[str], out_root: Path, strip: str = "") -> int:
    n = 0
    for m in tqdm(members, desc="extracting", unit="file"):
        target = out_root / (m[len(strip):] if strip and m.startswith(strip) else m)
        if target.exists() and target.stat().st_size == zf.getinfo(m).file_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, open(target, "wb") as dst:
            while True:
                buf = src.read(1 << 22)
                if not buf:
                    break
                dst.write(buf)
        n += 1
    return n


def _open_remote(url: str):
    from remotezip import RemoteZip

    return RemoteZip(url, timeout=120)


def fetch_zenodo_dataset(key: str, cfg: dict[str, Any], data_dir: Path, full: bool, max_cases: int | None = None) -> Path:
    dl = cfg["download"]
    root = data_dir / cfg["root"]
    archive_root = data_dir / "_archives"
    if full:
        zip_path = archive_root / dl["file"]
        download_resumable(dl["url"], zip_path, dl.get("size_bytes"))
        digest = md5_file(zip_path)
        if digest != dl["md5"]:
            raise RuntimeError(f"MD5 mismatch for {zip_path}: got {digest}, expected {dl['md5']}. Delete and retry.")
        log.info("MD5 verified for %s", zip_path.name)
        with zipfile.ZipFile(zip_path) as zf:
            # TotalSegmentator members start at the case folder; AMOS members start at 'amos22/'.
            zf.extractall(root.parent if key == "amos_ct" else root)
        return root

    last: Exception | None = None
    for attempt in range(1, 9):  # Zenodo/proxies occasionally drop long range-request sessions; reconnect and resume
        try:
            with _open_remote(dl["url"]) as zf:
                wanted, out_root = _partial_plan(key, cfg, zf, root, max_cases)
                _extract_members(zf, wanted, out_root)
            return root
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001 - network errors surface as several exception types
            last = exc
            log.warning("Connection problem (%s: %s); retry %d/8 in %ds. Completed files are kept.",
                        type(exc).__name__, str(exc)[:120], attempt, 3 * attempt)
            time.sleep(3 * attempt)
    raise RuntimeError(f"Download failed after 8 attempts: {last}. Re-run the same command to resume.")


def _partial_plan(key: str, cfg: dict[str, Any], zf, root: Path, max_cases: int | None) -> tuple[list[str], Path]:
    """Which archive members to extract (and where) for the evaluation subset of a dataset."""
    names = set(zf.namelist())
    if key == "totalsegmentator_ct":
        meta = pd.read_csv(io.BytesIO(zf.read("meta.csv")), sep=";", encoding="utf-8-sig")
        f = cfg["eval_filter"]
        split_col = cfg["metadata"]["columns"][f["column"]]
        cases = sorted(meta.loc[meta[split_col].astype(str).isin([str(v) for v in f["values"]]), cfg["metadata"]["case_id_column"]])
        if max_cases:
            cases = cases[:max_cases]
        wanted = ["meta.csv"]
        for c in cases:
            wanted.append(f"{c}/ct.nii.gz")
            wanted += [f"{c}/segmentations/{s}.nii.gz" for s in cfg["structures"]]
        missing = [w for w in wanted if w not in names]
        if missing:
            raise RuntimeError(f"{len(missing)} expected archive members missing, e.g. {missing[:3]}")
        return wanted, root
    if key == "amos_ct":
        rx = re.compile(r"^amos22/(imagesTr|imagesVa|labelsTr|labelsVa)/amos_(\d+)\.nii\.gz$")
        lo, hi = cfg["discovery"]["numeric_id_range"]
        wanted = ["amos22/dataset.json", "amos22/readme.md"]
        wanted += sorted(n for n in names if (m := rx.match(n)) and lo <= int(m.group(2)) <= hi)
        if max_cases:
            ids = sorted({rx.match(n).group(2) for n in wanted if rx.match(n)})[:max_cases]
            wanted = [n for n in wanted if not rx.match(n) or rx.match(n).group(2) in ids]
        return wanted, root.parent
    raise RuntimeError(f"No partial-download recipe for dataset '{key}'. Use --full.")


def fetch_synapse(cfg: dict[str, Any], data_dir: Path) -> Path:
    token = os.environ.get("SYNAPSE_AUTH_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "SYNAPSE_AUTH_TOKEN is empty. Create a personal access token at "
            "https://www.synapse.org/#!PersonalAccessTokens: and put it in .env (never share it)."
        )
    import synapseclient
    import synapseutils

    syn = synapseclient.Synapse()
    syn.login(authToken=token, silent=True)
    out = data_dir / cfg["root"]
    out.mkdir(parents=True, exist_ok=True)
    synapseutils.syncFromSynapse(syn, cfg["download"]["synapse_id"], path=str(out))
    return out
