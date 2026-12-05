PY ?= python3

.PHONY: help install check test data inspect models units scores evaluate rq1 rq3 report all clean-cache

help:
	@echo "make install    - pip install the package + dependencies"
	@echo "make check      - environment check (stage 00)"
	@echo "make test       - unit + wiring tests (no real data needed)"
	@echo "make data       - download evaluation subsets of TotalSegmentator + AMOS (stage 01, ~10 GB)"
	@echo "make inspect    - validate data layout + print lineage assumptions (stage 02)"
	@echo "make models     - run enabled segmentation models (stage 03; hours, GPU recommended)"
	@echo "make units      - per-case metrics (stage 04)"
	@echo "make scores     - risk scores + learned combiners (stage 05)"
	@echo "make evaluate   - RQ2 evaluation + verdict (stage 06)"
	@echo "make rq1        - shared-error analysis (stage 07)"
	@echo "make rq3        - subgroup analysis (stage 08)"
	@echo "make report     - REPORT.md + figures (stage 09)"
	@echo "make all        - stages 04-09 (assumes data + model predictions exist)"

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

check:
	$(PY) scripts/00_check_env.py

test:
	$(PY) -m pytest

data:
	$(PY) scripts/01_download_data.py --dataset totalsegmentator_ct
	$(PY) scripts/01_download_data.py --dataset amos_ct

inspect:
	$(PY) scripts/02_inspect_data.py

models:
	$(PY) scripts/03_run_models.py

units:
	$(PY) scripts/04_compute_units.py

scores:
	$(PY) scripts/05_score_labels.py

evaluate:
	$(PY) scripts/06_evaluate.py

rq1:
	$(PY) scripts/07_error_correlation.py

rq3:
	$(PY) scripts/08_subgroups.py

report:
	$(PY) scripts/09_make_report.py

all: units scores evaluate rq1 rq3 report

clean-cache:
	@echo "Per-case caches live in results/<run>/cache/. Delete that folder yourself to force recomputation."
