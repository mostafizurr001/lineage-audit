# lineage_audit: full run commands

Every command is run from the project root, `~/Documents/lineage_audit`, unless noted.
The steps are in the order you run them, from the first command to the last.

Assumed: macOS with zsh, Python 3.10 or newer, and a GPU for the model step (CPU works, but it is very slow).

---

## 1. Set up the environment

```bash
cd ~/Documents/lineage_audit
python3 -m venv .venv
source .venv/bin/activate
```

Install the core pipeline and the package:

```bash
make install
# same as: python3 -m pip install -r requirements.txt && python3 -m pip install -e .
```

Install PyTorch first (needed by the models). Pick the command from https://pytorch.org/get-started/locally/. Example for macOS CPU or MPS:

```bash
python3 -m pip install torch torchvision
```

Install the segmentation models (only the ones enabled in `configs/models.yaml`):

```bash
python3 -m pip install -r requirements-models.txt
```

CADS has no PyPI package. Clone it outside this project, then install it:

```bash
git clone https://github.com/murong-xu/CADS ~/CADS
cd ~/CADS && python3 -m pip install -e . && cd ~/Documents/lineage_audit
```

Then set the path in `.env` (open the file and edit it):

```bash
open -e .env        # set CADS_REPO=~/CADS
```

Optional, only for the MAMA-MIA dataset: set `SYNAPSE_AUTH_TOKEN=` in `.env`.

Settings in `.env` you can change:

| Variable | Default | Meaning |
|---|---|---|
| `LA_DEVICE` | `cpu` | `cpu` or CUDA `gpu` for model CLIs; CADS does not use Apple's MPS backend |
| `LA_N_JOBS` | `2` | parallel workers for stage 04 (each uses several GB of RAM) |
| `LA_DATA_DIR` | `./data` | where datasets live |
| `LA_PREDICTIONS_DIR` | `./data/predictions` | where model outputs go |
| `LA_RESULTS_DIR` | `./results` | where results go |

---

## 2. Check the setup

```bash
make test                          # 13 unit and wiring tests, no data needed
make check                         # environment check (stage 00), shows what is missing
```

`make test` is the same as `python3 -m pytest`.
`make check` is the same as `python3 scripts/00_check_env.py`.

---

## 3. Download the data (about 10 GB in total)

Use both targets, or run the two lines by hand:

```bash
make data
# same as:
python3 scripts/01_download_data.py --dataset totalsegmentator_ct
python3 scripts/01_download_data.py --dataset amos_ct
```

Options for `scripts/01_download_data.py`:

```bash
# smoke test: only the first 2 cases
python3 scripts/01_download_data.py --dataset totalsegmentator_ct --max-cases 2

# whole TotalSegmentator archive (23.6 GB), MD5-verified
python3 scripts/01_download_data.py --dataset totalsegmentator_ct --full
```

Then validate the layout and print the lineage assumptions:

```bash
make inspect
# same as: python3 scripts/02_inspect_data.py
```

Check one dataset only, or print the unverified lineage edges:

```bash
python3 scripts/02_inspect_data.py --dataset totalsegmentator_ct
python3 scripts/02_inspect_data.py --dataset amos_ct
```

---

## 4. Run the segmentation models (hours; GPU recommended)

First, a smoke test on 2 cases:

```bash
python3 scripts/03_run_models.py --limit 2
```

Run everything (this is resumable, so rerun it after an interruption):

```bash
make models
# same as: python3 scripts/03_run_models.py
```

Run one model or one dataset:

```bash
python3 scripts/03_run_models.py --model totalsegmentator
python3 scripts/03_run_models.py --model moose --dataset totalsegmentator_ct
python3 scripts/03_run_models.py --model cads --dataset amos_ct --limit 5
```

Retry or smoke-test one evaluation case only (CADS is CPU-only on macOS and may be slow):

```bash
python3 scripts/03_run_models.py --model cads --dataset totalsegmentator_ct --case s0450 --include-contaminated
```

Successful predictions are skipped on rerun; failed cases without a completed output file are retried.

Print the real output folder tree when the output layout is a guess (MOOSE and CADS). If it differs, edit `output.path_templates` and `label_map` in `configs/models.yaml`:

```bash
python3 scripts/03_run_models.py --probe moose --dataset totalsegmentator_ct
python3 scripts/03_run_models.py --probe cads --dataset totalsegmentator_ct
```

Run a model on datasets it was trained on (normally excluded). Use this only if you know what you are doing:

```bash
python3 scripts/03_run_models.py --include-contaminated
```

Place predictions from another model by hand under:

```
data/predictions/<model>/<dataset>/<case>/
```

---

## 5. Compute per-case metrics (stage 04)

```bash
make units
# same as: python3 scripts/04_compute_units.py
```

Output: `results/main/units.csv.gz`, `pairs.csv.gz`, `consensus.csv.gz`, `issues.csv.gz`.
It writes a cache in `results/main/cache/`. To force recomputation, delete that folder yourself:

```bash
rm -rf results/main/cache
```

---

## 6. Risk scores and learned combiners (stage 05)

```bash
make scores
# same as: python3 scripts/05_score_labels.py
```

Output: `results/main/audit_scores.csv.gz`, `results/main/scoring_meta.json`.

Optional: import an external baseline (Quality Sentinel). Write its scores to
`results/main/external_scores/quality_sentinel.csv` with columns `dataset,case_id,structure,model,risk`,
then rerun stages 05 and 06:

```bash
make scores
make evaluate
```

---

## 7. Evaluate RQ2 and the verdict (stage 06)

```bash
make evaluate
# same as: python3 scripts/06_evaluate.py
```

Output: `results/main/rq2_metrics.csv`, `results/main/rq2_paired.csv`, `results/main/verdict.json`.

Read the verdict:

```bash
cat results/main/verdict.json
```

---

## 8. RQ1: shared-error analysis (stage 07)

```bash
make rq1
# same as: python3 scripts/07_error_correlation.py
```

Output: `results/main/rq1_pairs.csv`, `results/main/rq1_contrast.csv`, `results/main/rq1_all_model_miss.csv`.

---

## 9. RQ3: subgroup analysis (stage 08)

```bash
make rq3
# same as: python3 scripts/08_subgroups.py
```

Output: `results/main/rq3_subgroups.csv`, `results/main/rq3_summary.csv`.

---

## 10. Report and figures (stage 09)

```bash
make report
# same as: python3 scripts/09_make_report.py
```

Output: `results/main/REPORT.md` and `results/main/figures/`.

Open the report:

```bash
open results/main/REPORT.md
open results/main/figures
```

---

## 11. Shortcut: stages 04 to 09 in one go

This needs the data and the model predictions to exist already (steps 3 and 4):

```bash
make all
# runs: units scores evaluate rq1 rq3 report
```

---

## 12. Clean up

Show where the caches are (this does not delete anything):

```bash
make clean-cache
```

Delete the caches of the run manually, then rerun stage 04:

```bash
rm -rf results/main/cache
make units
```

Remove the results of a run (this is permanent, so check the path first):

```bash
ls results/main
rm -rf results/main
```

Remove the virtual environment (permanent):

```bash
deactivate
rm -rf .venv
```

---

## 13. Other useful commands

Change the run name or other settings: edit `configs/experiment.yaml`. Key settings:

| Key | Current value | Meaning |
|---|---|---|
| `run_name` | `main` | results go to `results/<run_name>/` |
| `spacing_mm` | `3.0` | grid for metrics (use `1.5` for a finer, slower run) |
| `primary_threshold` | `0.8` | Dice threshold that defines an error |
| `bootstrap.n` | `2000` | bootstrap samples |
| `correlation.n_permutations` | `1000` | permutations for RQ1 |

Enable a model: edit `configs/models.yaml` (set `enabled: true`) and install its package.
Enable a dataset: edit `configs/datasets.yaml` (set `enabled: true`).

Show the Makefile targets at any time:

```bash
make help
```

---

## Quick reference: the whole run, A to Z

```bash
cd ~/Documents/lineage_audit
source .venv/bin/activate          # after: python3 -m venv .venv
make install
make test
make check
make data
make inspect
python3 scripts/03_run_models.py --limit 2     # smoke test
make models                                     # hours; resumable
make units
make scores
make evaluate
make rq1
make rq3
make report
cat results/main/verdict.json
open results/main/REPORT.md
```

Or, after the models are done: `make all` runs units through report.
