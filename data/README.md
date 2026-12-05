# data/

Real public datasets are fetched here by `scripts/01_download_data.py`. They are not bundled because they are
tens of gigabytes and must come from their official sources (this also keeps their licenses intact).

| Folder | Source | What is fetched by default | License (as published) |
|---|---|---|---|
| `totalsegmentator/Totalsegmentator_dataset_v201/` | Zenodo [10047292](https://doi.org/10.5281/zenodo.10047292), v2.0.1 | `meta.csv` + the 89 official **test** cases (CT + 20 expert-reference structures), about 2 GB via HTTP range requests. `--full` fetches and MD5-verifies the full 23.6 GB archive (`md5 fe250e5718e0a3b5df4c4ea9d58a62fe`). | CC BY 4.0 |
| `amos/amos22/` | Zenodo [7155725](https://doi.org/10.5281/zenodo.7155725) | CT cases with id <= 500 from `imagesTr/imagesVa` + `labelsTr/labelsVa` | Zenodo: CC BY 4.0; shipped `dataset.json`: CC-BY-SA 4.0 - check before redistributing |
| `mamamia/` (optional) | Synapse `syn60868042` | everything (needs `SYNAPSE_AUTH_TOKEN` in `.env`) | CC BY-NC |
| `predictions/<model>/<dataset>/<case>/` | produced by `scripts/03_run_models.py` | - | follows each model's license |
| `inventory_<dataset>.csv` | written by stage 02 | evaluation case list with metadata | - |

Layout facts for TotalSegmentator and AMOS were read from the real archives (zip central directories, `meta.csv`,
`dataset.json`). The MAMA-MIA layout in `configs/datasets.yaml` is **not** verified; stage 02 tells you what to fix.
