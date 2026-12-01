# One-command entry points. Every GPU target runs the steps of a YAML config in configs/ through
# scripts/run_config.py; add DRY=1 to print (and check) the commands without running anything.
# The report has its own Makefile in report/ (make report).

PYTHON ?= python3
RUN    := $(PYTHON) scripts/run_config.py
DRYFLAG := $(if $(filter 1 yes true,$(DRY)),--dry-run,)

.DEFAULT_GOAL := help
.PHONY: help setup data sample-data train eval eval-release eval-test results test lint report clean

help:  ## list the targets
	@echo "Usage: make <target> [DRY=1]"
	@echo ""
	@printf "  %-12s %-64s %s\n" \
	  setup       "pip install -r requirements.txt -r requirements-dev.txt"        "CPU" \
	  data        "download the public datasets (scripts/download_data.py)"        "CPU, network" \
	  sample-data "first 32 rows of every dataset -> data/hf/sample/"              "CPU, network" \
	  train       "refiner: one pass, then continuation to convergence"            "CUDA GPU >= 24 GB" \
	  ""          "  configs/refiner_train.yaml, configs/refiner_continue.yaml"    "" \
	  eval        "gated zoom, then refiner evaluation, on the validation sets"    "CUDA GPU >= 24 GB" \
	  ""          "  configs/zoom_validation.yaml (no checkpoint needed), then"    "" \
	  ""          "  configs/refiner_eval.yaml (needs the checkpoints of make train)" "" \
	  eval-release "refiner evaluation of the RELEASED checkpoints (main + unseen)" "CUDA GPU >= 24 GB" \
	  ""          "  unpack the release archive at the repository root first"      "" \
	  eval-test   "gated zoom on the hidden test sets -> server submission files"  "CUDA GPU >= 24 GB" \
	  ""          "  configs/zoom_test.yaml -> outputs/repro/paper_p6_test/submit/" "" \
	  results     "tables and figures from the saved outputs (make_results.py)"    "CPU" \
	  test        "python3 -m pytest -q"                                            "CPU" \
	  lint        "ruff check + ruff format --check"                                "CPU" \
	  report      "build the LaTeX report (report/Makefile)"                        "CPU" \
	  clean       "remove Python and tool caches (keeps data/ and outputs/)"        "CPU"
	@echo ""
	@echo "  DRY=1 with train / eval / eval-release / eval-test: check and print the commands, run nothing (no GPU)."
	@echo "  The reported runs used one RTX PRO 4500 Blackwell Server Edition (32 GB), except the budget-280"
	@echo "  continuation and its evaluation (GeForce RTX 5090, 32 GB) and the second zoom timing device"
	@echo "  (RTX A4000, 16 GB); see configs/README.md."

setup:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

data:
	$(PYTHON) scripts/download_data.py --what all

sample-data:
	$(PYTHON) scripts/download_data.py --what all --sample 32

train:
	$(RUN) configs/refiner_train.yaml $(DRYFLAG)
	$(RUN) configs/refiner_continue.yaml $(DRYFLAG)

# zoom_validation first: it needs no checkpoint. refiner_eval reads the checkpoints written by `make train`
# (outputs/repro/); for the released checkpoints use eval-release.
eval:
	$(RUN) configs/zoom_validation.yaml $(DRYFLAG)
	$(RUN) configs/refiner_eval.yaml $(DRYFLAG)

# Released refiner checkpoints (archive unpacked at the repository root): the converged run-4 rows, the run-3 one-pass
# rows and the 4k rows at 140 and 280, plus the unseen sets at 140. Results go to outputs/repro/refiner_run4/.
RELEASE_CK := CK3=outputs/ckpt_refiner3 CK4_140=outputs/ckpt_refiner4/rung140 CK4_280=outputs/ckpt_refiner4/rung280
eval-release:
	$(RUN) configs/refiner_eval.yaml --set $(RELEASE_CK) --only run4_eval_140 run4_transfer_140 run4_eval_280 $(DRYFLAG)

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
