#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INIT_CKPT="${1:?usage: $0 INIT_CKPT APTAMER_HF_DATASET [OUTPUT_DIR]}"
DATASET="${2:?usage: $0 INIT_CKPT APTAMER_HF_DATASET [OUTPUT_DIR]}"
OUTPUT_DIR="${3:-${ROOT}/outputs/aptamer_cpt}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" \
  reference_alignment/code/continued_pretrain_reference.py \
  --init-ckpt "${INIT_CKPT}" \
  --dataset "${DATASET}" \
  --vocab "${ROOT}/vocab.txt" \
  --output-dir "${OUTPUT_DIR}" \
  --max-epochs 3 \
  --learning-rate 1e-4 \
  --weight-decay 1e-5 \
  --max-grad-norm 1.0 \
  --batch-size 16 \
  --eval-batch-size 16 \
  --num-workers "${NUM_WORKERS:-4}" \
  --precision bf16-mixed \
  --ema-decay 0.99 \
  --eos-loss-weight 32 \
  --causal-block-training \
  --seed 42

