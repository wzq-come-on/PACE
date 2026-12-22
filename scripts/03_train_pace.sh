#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT=${DATA_ROOT:-data}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs}
DATASETS=${DATASETS:-"DB15K MKG-W MKG-Y"}
SEEDS=${SEEDS:-"20260904 20260905 20260906"}
DEVICE=${DEVICE:-cuda:0}

for dataset in $DATASETS; do
  case "$dataset" in
    DB15K) radius=0.2 ;;
    MKG-W) radius=0.3 ;;
    MKG-Y) radius=0.2 ;;
    *) echo "Unknown benchmark $dataset" >&2; exit 1 ;;
  esac
  for seed in $SEEDS; do
    python train.py \
      --data-root "$DATA_ROOT" \
      --dataset "$dataset" \
      --gate-radius "$radius" \
      --output-dir "$OUTPUT_ROOT/${dataset}_s${seed}" \
      --device "$DEVICE" \
      --seed "$seed"
  done
done
