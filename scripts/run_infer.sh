#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT="${CHECKPOINT:-./outputs/best_fasterrcnn.pt}"
INPUT_PATH="${INPUT_PATH:-./data/Data_Set_Spruce_Bark_Beetle/vertical/Viken_20180918/Images}"
OUTPUT_DIR="${OUTPUT_DIR:-./predictions}"
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.5}"
DEVICE="${DEVICE:-cuda}"
SAVE_ANNOTATED="${SAVE_ANNOTATED:-1}"
MIN_SIZE="${MIN_SIZE:-800}"
MAX_SIZE="${MAX_SIZE:-1333}"
MAX_IMAGES="${MAX_IMAGES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

ARGS=(
  --checkpoint "${CHECKPOINT}"
  --input "${INPUT_PATH}"
  --output-dir "${OUTPUT_DIR}"
  --score-threshold "${SCORE_THRESHOLD}"
  --min-size "${MIN_SIZE}"
  --max-size "${MAX_SIZE}"
  --max-images "${MAX_IMAGES}"
  --device "${DEVICE}"
)

if [[ "${SAVE_ANNOTATED}" == "1" ]]; then
  ARGS+=(--save-annotated-images)
fi

"${PYTHON_BIN}" infer_forest_detector.py "${ARGS[@]}"
