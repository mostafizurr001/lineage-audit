# Lineage-aware, ground-truth-free auditing of AI-generated segmentation labels

Public medical datasets increasingly contain labels produced (or pre-labelled) by AI models, and those models
are often trained on each other's outputs. When several models agree, that agreement may only mean they share
the same ancestry and the same blind spots. This project tests whether **using the training lineage of the
auditing models** lets us find wrong AI labels that naive consensus misses, and whether the answer can be
checked against **real expert references** (no synthetic data, no simulated errors, no hard-coded results).

## Research questions and the rule that decides them

| | Question | Where answered |
|---|---|---|
| RQ1 | Do models with overlapping training lineage make the *same* errors more often than models with independent lineage, after controlling for structure and size difficulty? | `scripts/07_error_correlation.py` |
| RQ2 | Does a lineage-aware score find real labelling errors (Dice vs expert reference < tau) better than naive consensus, majority vote, STAPLE and plausibility-only scores? | `scripts/06_evaluate.py` |
| RQ3 | Do subgroup disparities (scanner, site, sex, age, pathology) estimated *without* references match the disparities measured *with* expert references? | `scripts/08_subgroups.py` |

**Pre-specified decision rule** (`configs/experiment.yaml:decision`, applied mechanically in `evaluate.decide`):
the main hypothesis is **SUPPORTED** only if the 95% paired cluster-bootstrap CI of the AUROC gain over the
strongest non-lineage method excludes 0 on at least 2 datasets. It is **NOT SUPPORTED** if that fails with at
least 3 evaluable datasets, and **INCONCLUSIVE** otherwise. The strongest competitor is chosen by its
point-estimate on the same data, which favours the baselines. A negative or inconclusive outcome is a valid
result and is reported as such.

## What is in the box, and what is not

Included: all code, configs, `.env.example`, downloaders with integrity checks, tests, and a Makefile.
Not included (by necessity, not omission):

* **The datasets.** They are 20+ GB, must come from their official hosts, and carry their own licenses. `scripts/01_download_data.py` fetches them (about 10 GB with the default evaluation-subset mode).
* **Model weights / predictions.** Segmentation models must be installed and run on your machine (`requirements-models.txt`); a GPU is strongly recommended.
* **Any result.** There are no numbers in this repository. Results appear in `results/<run_name>/` only after you run the pipeline.

## Run order

```bash
cd lineage_audit
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
make install                                                # or: pip install -r requirements.txt && pip install -e .
make test                                                   # 13 tests; no data needed
python scripts/00_check_env.py                              # what is missing on this machine

# 1. real data
python scripts/01_download_data.py --dataset totalsegmentator_ct      # 89 test cases, ~2 GB
python scripts/01_download_data.py --dataset amos_ct                  # CT cases, several GB
python scripts/02_inspect_data.py                                      # validates layout, prints lineage assumptions

# 2. models (see "Enabling models" below), then
python scripts/03_run_models.py --limit 2                              # smoke test on 2 cases
python scripts/03_run_models.py                                        # everything (resumable)

# 3. analysis
python scripts/04_compute_units.py      # per-case metrics from real images/references/masks
python scripts/05_score_labels.py       # baselines, lineage-aware scores, cross-fitted learners
python scripts/06_evaluate.py           # RQ2 + verdict.json
python scripts/07_error_correlation.py  # RQ1
python scripts/08_subgroups.py          # RQ3
python scripts/09_make_report.py        # results/<run>/REPORT.md + figures
```

Every stage fails with a plain-language message if its inputs are missing; none substitutes generated data.

## Enabling models (the one step that needs your judgment)

The lineage analysis needs **at least 3 models, with at least one lineage-sharing pair and one lineage-independent
pair, none of which saw the evaluation cases**. `configs/models.yaml` ships with:

| Model | Status |
|---|---|
| `totalsegmentator` | enabled; command flags checked by `00_check_env.py` |
| `moose` (`clin_ct_organs`) | enabled; command from its README; **output layout is a best guess** - run `python scripts/03_run_models.py --probe moose --dataset totalsegmentator_ct` and edit `output.path_templates` / `label_map` if needed |
| `cads` | enabled but skipped until `CADS_REPO` in `.env` points to your clone of github.com/murong-xu/CADS; task 551 outputs one multilabel volume per case |
| `multitalent` | disabled template: weights location and outputs were not found in its README |

You can also place predictions from any other model by hand under `data/predictions/<model>/<dataset>/<case>/`
in the layout declared for it in `models.yaml` (add a model entry with `enabled: true` and no command).

On macOS, CADS runs on CPU (its device selection uses CUDA, not Apple's MPS backend) and can be very slow.
The configured CPU run limits preprocessing and saving to one worker each to reduce memory pressure. Test
or retry a single case with `--case <case_id>` before starting a full dataset run.

**The lineage graph is a set of claims, and several are unverified.** The CADS and MOOSE READMEs do not list
their training data; the edges marked `verified: false` in `models.yaml` come from the literature survey that
motivated this project and must be confirmed in the model papers/data cards. `02_inspect_data.py` prints them.
Consequences you should expect:

* Under the default (conservative) `contamination_policy: exclude`, CADS is dropped on the TotalSegmentator test set because its documented labels derive from TotalSegmentator data and its training splits are `unknown`. Then only 2 models remain and the verdict is **INCONCLUSIVE** by design. If you confirm that CADS excluded the TotalSegmentator test cases, set its `splits` accordingly and remove the derived-label edge; if you cannot confirm, evaluate on data you can show was unseen.
* AMOS is excluded for any model whose training data may include it.
* Add further held-out CT datasets (BTCV, KiTS, ...) as extra entries in `configs/datasets.yaml` after checking their licenses; the layout fields are the only thing to fill in.

## Importing external baselines (e.g. Quality Sentinel)

Run the other method yourself (code: github.com/Schuture/Quality-Sentinel), write
`results/<run_name>/external_scores/quality_sentinel.csv` with columns `dataset,case_id,structure,model,risk`
(higher = more likely wrong) and re-run stages 05-06. It then appears as `ext_quality_sentinel` and is included in
the "strongest non-lineage method" comparison. No score is ever imported implicitly.

## Method in one page

* **Units.** One *audited label* = (case, structure, model). Target: Dice vs expert reference < tau (0.7 / 0.8 / 0.9; 0.8 is primary).
* **Ground-truth-free scores** (only masks and image are used): naive consensus, leave-one-out majority vote, leave-one-out and all-model STAPLE (SimpleITK), and the proposed `risk_lineage` (agreement with each other model weighted by `1 - overlap`, overlap = weighted Jaccard of training-data ancestry) plus `risk_indep` / `risk_shared` / `risk_gap`.
* **Plausibility features**: volume, connected components, sphericity, fill ratio, relative intensity, normalised position (robust z-scored within dataset/structure/model, no labels).
* **Learned combiners** (logistic regression, out-of-fold): plausibility only, + consensus, + lineage features. The consensus-vs-lineage contrast is the ablation that isolates the value of lineage. Evaluation is leave-one-dataset-out when >= 2 multi-model datasets exist, otherwise site-held-out grouped K-fold within the dataset (flagged in the output).
* **Statistics.** AUROC, AP, recall at a 10% review budget, ECE; case-cluster bootstrap CIs (paired for all comparisons); within-stratum permutation tests (RQ1); Mann-Whitney on case-level rates with Benjamini-Hochberg FDR (RQ3).

## Directory layout

```
configs/      experiment.yaml  datasets.yaml  models.yaml     (all scientific choices live here)
scripts/      00_check_env ... 09_make_report                 (thin CLIs, one per stage)
src/lineage_audit/
  config.py imaging.py datasets.py models.py downloads.py     (I/O)
  lineage.py metrics.py features.py                           (core definitions)
  pipeline.py scoring.py                                      (tables -> scores)
  evaluate.py correlation.py subgroups.py stats.py            (RQ2, RQ1, RQ3, statistics)
tests/        test_core.py (math)  test_wiring.py (end-to-end plumbing on throw-away volumes)
data/         downloads land here        results/   outputs land here (per run_name)
.env          paths, device, Synapse token placeholder
```

## Outputs (`results/<run_name>/`)

`units.csv.gz` `pairs.csv.gz` `consensus.csv.gz` `issues.csv.gz` (stage 04) | `audit_scores.csv.gz` `scoring_meta.json` (05) |
`rq2_metrics.csv` `rq2_paired.csv` `verdict.json` (06) | `rq1_pairs.csv` `rq1_contrast.csv` `rq1_all_model_miss.csv` (07) |
`rq3_subgroups.csv` `rq3_summary.csv` (08) | `REPORT.md` `figures/` (09). Per-case caches in `cache/` make stage 04 resumable.

## Honest limitations

* The expert references are partly AI-made (TotalSegmentator and AMOS annotators started from model output). "Error" means disagreement with an imperfect reference, and the framing is about reference-validated flagging, not absolute truth.
* A published method may already do well on real errors; the pre-specified rule exists so that this outcome is reported, not hidden.
* Dice is computed on a decimated grid (default 3 mm) for tractability; set `spacing_mm: 1.5` to tighten.
* Residual confounding: structure x size strata do not capture every source of shared difficulty. RQ1 therefore reports the sharing-vs-independent *contrast*, and with few models it generalises across cases, not across the population of possible models.
* Subgroup analysis needs per-case metadata: TotalSegmentator provides it (sex, age, site, scanner, pathology); AMOS does not.
* Licenses: AMOS lists CC BY 4.0 on Zenodo but CC-BY-SA 4.0 in its `dataset.json`; MAMA-MIA is CC BY-NC. Check terms before redistributing derived files.

## What was and was not tested while building this

Verified: unit tests of all math (Dice, STAPLE, AUROC, BH-FDR, bootstrap, features, lineage/contamination); an end-to-end run of stages 04-09 on throw-away geometric volumes (wiring only, discarded); the real download + readers on 2 real cases each of TotalSegmentator and AMOS (all 20 / 14 reference structures read); the Zenodo MD5 values and archive layouts.
**Not** tested: running any real segmentation model (no GPU/model weights in the build environment), so the MOOSE/CADS command lines and output layouts follow their READMEs and may need the `--probe` adjustment above; the optional MAMA-MIA track (needs your Synapse login; its layout is unverified); the full-scale runtime.
