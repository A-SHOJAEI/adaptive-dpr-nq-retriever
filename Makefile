SHELL := /bin/bash
PYTHON ?= python

CONFIG ?= configs/nq_experiment.yaml

.PHONY: setup run clean

setup:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) run_experiment.py --config $(CONFIG)

run-eval-only:
	$(PYTHON) run_experiment.py --config $(CONFIG) --skip-training

clean:
	rm -rf data/processed artifacts/checkpoints artifacts/indexes
	rm -f artifacts/results.json artifacts/report.md
