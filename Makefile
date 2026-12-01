# One-command entry points. Every GPU target runs the steps of a YAML config in configs/ through
# scripts/run_config.py; add DRY=1 to print (and check) the commands without running anything.
# The report has its own Makefile in report/ (make report).

PYTHON ?= python3
RUN    := $(PYTHON) scripts/run_config.py
DRYFLAG := $(if $(filter 1 yes true,$(DRY)),--dry-run,)

.DEFAULT_GOAL := help
.PHONY: help setup data sample-data train eval eval-test results test lint report clean

help:  ## list the targets
	@echo "Usage: make <target> [DRY=1]"
	@echo ""
	@printf "  %-12s %-64s %s\n" \
	  setup       "pip install -r requirements.txt -r requirements-dev.txt"        "CPU" \
	  data        "download the public datasets (scripts/download_data.py)"        "CPU, network" \
	  sample-data "first 32 rows of every dataset -> data/hf/sample/"              "CPU, network" \
	  train       "refiner: one pass, then continuation to convergence"            "CUDA GPU >= 24 GB" \
	  ""          "  configs/refiner_train.yaml, configs/refiner_continue.yaml"    "" \
	  eval        "refiner evaluation + gated zoom on the validation sets"         "CUDA GPU >= 24 GB" \
	  ""          "  configs/refiner_eval.yaml, configs/zoom_validation.yaml"      "" \
	  eval-test   "gated zoom on the hidden test sets -> server submission files"  "CUDA GPU >= 24 GB" \
	  ""          "  configs/zoom_test.yaml -> outputs/repro/paper_p6_test/submit/" "" \
	  results     "tables and figures from the saved outputs (make_results.py)"    "CPU" \
	  test        "python3 -m pytest -q"                                            "CPU" \
	  lint        "ruff check + ruff format --check"                                "CPU" \
	  report      "build the LaTeX report (report/Makefile)"                        "CPU" \
	  clean       "remove Python and tool caches (keeps data/ and outputs/)"        "CPU"
	@echo ""
	@echo "  DRY=1 with train / eval / eval-test: check and print the commands, run nothing (no GPU needed)."
	@echo "  The reported runs used one RTX PRO 4500 Blackwell Server Edition (32 GB); see configs/README.md."

setup:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

data:
	$(PYTHON) scripts/download_data.py --what all

sample-data:
	$(PYTHON) scripts/download_data.py --what all --sample 32

train:
	$(RUN) configs/refiner_train.yaml $(DRYFLAG)
	$(RUN) configs/refiner_continue.yaml $(DRYFLAG)

eval:
	$(RUN) configs/refiner_eval.yaml $(DRYFLAG)
	$(RUN) configs/zoom_validation.yaml $(DRYFLAG)

eval-test:
	$(RUN) configs/zoom_test.yaml $(DRYFLAG)

results:
	$(PYTHON) scripts/make_results.py

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check . && $(PYTHON) -m ruff format --check .

report:
	$(MAKE) -C report

clean:
	find . -name __pycache__ -type d -prune -not -path "./.git/*" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
