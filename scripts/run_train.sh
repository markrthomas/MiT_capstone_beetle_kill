#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-./data/Data_Set_Spruce_Bark_Beetle}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
LABEL_MODE="${LABEL_MODE:-tree_damage}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-2}"
LR="${LR:-0.0005}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
NUM_WORKERS="${NUM_WORKERS:-4}"
VAL_RATIO="${VAL_RATIO:-0.2}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
MIN_SIZE="${MIN_SIZE:-800}"
MAX_SIZE="${MAX_SIZE:-1333}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" train_forest_detector.py \
  --data-root "${DATA_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --label-mode "${LABEL_MODE}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --num-workers "${NUM_WORKERS}" \
  --val-ratio "${VAL_RATIO}" \
  --seed "${SEED}" \
  --min-size "${MIN_SIZE}" \
  --max-size "${MAX_SIZE}" \
  --max-samples "${MAX_SAMPLES}" \
  --device "${DEVICE}"
