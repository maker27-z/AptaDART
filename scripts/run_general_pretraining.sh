#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${1:?usage: $0 HF_DATASET_DIR [OUTPUT_DIR]}"
OUTPUT_DIR="${2:-${ROOT}/outputs/general_pretraining}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" main.py \
  mode=train \
  model=rna-small-89M \
  data.dataset_path="${DATASET}" \
  data.rna_path="${DATASET}" \
  data.tokenizer_name_or_path="${ROOT}/vocab.txt" \
  loader.global_batch_size=128 \
  loader.eval_global_batch_size=128 \
  loader.num_workers="${NUM_WORKERS:-16}" \
  trainer.devices=1 \
  trainer.accumulate_grad_batches=1 \
  trainer.max_steps="${MAX_STEPS:-228016}" \
  trainer.precision=bf16-mixed \
  trainer.gradient_clip_val=1.0 \
  optim.lr=3e-4 \
  optim.weight_decay=0 \
  training.ema=0.9999 \
  checkpointing.save_dir="${OUTPUT_DIR}" \
  checkpointing.resume_from_ckpt=false \
  hydra.run.dir="${OUTPUT_DIR}"

