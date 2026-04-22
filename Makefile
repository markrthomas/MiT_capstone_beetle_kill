PYTHON ?= python3
VENV ?= .venv
PIP ?= $(VENV)/bin/pip
PY ?= $(VENV)/bin/python

DATA_ROOT ?= ./data/Data_Set_Spruce_Bark_Beetle
OUTPUT_DIR ?= ./outputs
PRED_DIR ?= ./predictions
CHECKPOINT ?= $(OUTPUT_DIR)/best_fasterrcnn.pt
INPUT_PATH ?= ./data/Data_Set_Spruce_Bark_Beetle/vertical/Viken_20180918/Images
LABEL_MODE ?= tree_damage
DEVICE ?= cuda
EPOCHS ?= 20
BATCH_SIZE ?= 2
SCORE_THRESHOLD ?= 0.5
IOU_THRESHOLD ?= 0.5
MIN_SIZE ?= 800
MAX_SIZE ?= 1333
MAX_SAMPLES ?= 0
MAX_IMAGES ?= 0
NUM_WORKERS ?= 4

.PHONY: help venv install setup test-venv test-install test check train infer eval smoke-test smoke-test-gpu all clean

help:
	@echo "Targets:"
	@echo "  make setup      # create venv, install deps, make scripts executable"
	@echo "  make test-install # create isolated test venv and install test deps when network is available"
	@echo "  make test       # run automated unit tests (falls back to PYTHON if .alltest_venv lacks pytest)"
	@echo "  make check      # run test + smoke-test"
	@echo "  make train      # train detector"
	@echo "  make infer      # run inference and save predictions"
	@echo "  make eval       # evaluate per-class metrics"
	@echo "  make smoke-test # tiny CPU end-to-end pipeline check with artifact assertions"
	@echo "  make smoke-test-gpu # tiny CUDA check (falls back if unavailable)"
	@echo "  make all        # train + infer + eval"
	@echo "  make clean      # remove generated artifacts"
	@echo ""
	@echo "Override variables as needed, e.g.:"
	@echo "  make train DEVICE=cpu EPOCHS=5"

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

setup: install
	chmod +x scripts/run_train.sh scripts/run_infer.sh

test-venv:
	rm -rf .alltest_venv
	@if [ -x "$(PY)" ]; then \
		$(PY) -m venv .alltest_venv; \
	else \
		$(PYTHON) -m venv .alltest_venv; \
	fi

test-install: test-venv
	@if .alltest_venv/bin/pip install --upgrade pip && \
		.alltest_venv/bin/pip install -r requirements.txt -r requirements-dev.txt; then \
		echo "Installed test dependencies into .alltest_venv"; \
	else \
		echo "WARNING: unable to install test dependencies into .alltest_venv (likely offline)." >&2; \
		echo "WARNING: 'make test' will fall back to \`$(PYTHON) -m pytest\` if available." >&2; \
	fi

test:
	@if [ -x .alltest_venv/bin/python ] && .alltest_venv/bin/python -c "import pytest" >/dev/null 2>&1; then \
		PYTHONPATH=. .alltest_venv/bin/python -m pytest -q; \
	else \
		echo "INFO: pytest not available in .alltest_venv; falling back to $(PYTHON)." >&2; \
		PYTHONPATH=. $(PYTHON) -m pytest -q; \
	fi

check: test smoke-test

train:
	DATA_ROOT=$(DATA_ROOT) \
	OUTPUT_DIR=$(OUTPUT_DIR) \
	LABEL_MODE=$(LABEL_MODE) \
	EPOCHS=$(EPOCHS) \
	BATCH_SIZE=$(BATCH_SIZE) \
	NUM_WORKERS=$(NUM_WORKERS) \
	MIN_SIZE=$(MIN_SIZE) \
	MAX_SIZE=$(MAX_SIZE) \
	MAX_SAMPLES=$(MAX_SAMPLES) \
	DEVICE=$(DEVICE) \
	PYTHON_BIN=$(PY) \
	scripts/run_train.sh

infer:
	CHECKPOINT=$(CHECKPOINT) \
	INPUT_PATH=$(INPUT_PATH) \
	OUTPUT_DIR=$(PRED_DIR) \
	SCORE_THRESHOLD=$(SCORE_THRESHOLD) \
	MIN_SIZE=$(MIN_SIZE) \
	MAX_SIZE=$(MAX_SIZE) \
	MAX_IMAGES=$(MAX_IMAGES) \
	DEVICE=$(DEVICE) \
	PYTHON_BIN=$(PY) \
	SAVE_ANNOTATED=1 \
	scripts/run_infer.sh

eval:
	$(PY) eval_metrics.py \
		--data-root $(DATA_ROOT) \
		--predictions-json $(PRED_DIR)/predictions.json \
		--label-mode $(LABEL_MODE) \
		--score-threshold $(SCORE_THRESHOLD) \
		--iou-threshold $(IOU_THRESHOLD) \
		--output-json $(PRED_DIR)/metrics.json

all: train infer eval

smoke-test:
	$(PY) train_forest_detector.py \
		--data-root $(DATA_ROOT) \
		--output-dir ./.smoke/outputs \
		--label-mode $(LABEL_MODE) \
		--epochs 1 \
		--batch-size 1 \
		--num-workers 0 \
		--val-ratio 0.25 \
		--seed 123 \
		--max-samples 16 \
		--min-size 320 \
		--max-size 640 \
		--device cpu
	$(PY) infer_forest_detector.py \
		--checkpoint ./.smoke/outputs/best_fasterrcnn.pt \
		--input $(INPUT_PATH) \
		--output-dir ./.smoke/predictions \
		--score-threshold 0.2 \
		--write-json-min-score 0.01 \
		--max-images 8 \
		--min-size 320 \
		--max-size 640 \
		--device cpu
	$(PY) eval_metrics.py \
		--data-root $(DATA_ROOT) \
		--predictions-json ./.smoke/predictions/predictions.json \
		--label-mode $(LABEL_MODE) \
		--score-threshold 0.2 \
		--iou-threshold 0.3 \
		--output-json ./.smoke/predictions/metrics.json
	$(PY) scripts/verify_smoke_outputs.py \
		--predictions-json ./.smoke/predictions/predictions.json \
		--metrics-json ./.smoke/predictions/metrics.json \
		--expected-images 8 \
		--min-total-predictions 1 \
		--min-images-with-predictions 1

smoke-test-gpu:
	@if ! $(PY) -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then \
		echo "CUDA unavailable in current environment. Run 'make smoke-test' instead."; \
		exit 1; \
	fi
	$(PY) train_forest_detector.py \
		--data-root $(DATA_ROOT) \
		--output-dir ./.smoke-gpu/outputs \
		--label-mode $(LABEL_MODE) \
		--epochs 1 \
		--batch-size 1 \
		--num-workers 0 \
		--val-ratio 0.25 \
		--seed 123 \
		--max-samples 16 \
		--min-size 320 \
		--max-size 640 \
		--device cuda
	$(PY) infer_forest_detector.py \
		--checkpoint ./.smoke-gpu/outputs/best_fasterrcnn.pt \
		--input $(INPUT_PATH) \
		--output-dir ./.smoke-gpu/predictions \
		--score-threshold 0.2 \
		--max-images 8 \
		--min-size 320 \
		--max-size 640 \
		--device cuda
	$(PY) eval_metrics.py \
		--data-root $(DATA_ROOT) \
		--predictions-json ./.smoke-gpu/predictions/predictions.json \
		--label-mode $(LABEL_MODE) \
		--score-threshold 0.2 \
		--iou-threshold 0.3 \
		--output-json ./.smoke-gpu/predictions/metrics.json

clean:
	rm -rf $(OUTPUT_DIR) $(PRED_DIR) ./.smoke ./.smoke-gpu
