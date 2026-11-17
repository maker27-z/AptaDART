#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CPT_CKPT="${1:?usage: $0 CPT_CKPT CHOSEN_FASTA REJECTED_FASTA REPLAY_CSV [OUTPUT_DIR]}"
CHOSEN="${2:?usage: $0 CPT_CKPT CHOSEN_FASTA REJECTED_FASTA REPLAY_CSV [OUTPUT_DIR]}"
REJECTED="${3:?usage: $0 CPT_CKPT CHOSEN_FASTA REJECTED_FASTA REPLAY_CSV [OUTPUT_DIR]}"
REPLAY="${4:?usage: $0 CPT_CKPT CHOSEN_FASTA REJECTED_FASTA REPLAY_CSV [OUTPUT_DIR]}"
OUTPUT_DIR="${5:-${ROOT}/outputs/diffusion_dpo}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" "${PYTHON_BIN}" \
  dpo_block_offline_finetune.py \
  --positive_data "${CHOSEN}" \
  --negative_data "${REJECTED}" \
  --checkpoint "${CPT_CKPT}" \
  --vocab_path "${ROOT}/vocab.txt" \
  --pairing_strategy index \
  --min_sequence_length 2 \
  --max_sequence_length 200 \
  --model rna-small-89M \
  --device cuda:0 \
  --reference_device cuda:1 \
  --batch_size 2 \
  --num_noise_samples 4 \
  --dpo_sampling_eps_min 0.30 \
  --dpo_sampling_eps_max 0.80 \
  --gradient_accumulation_steps 1 \
  --learning_rate 5e-6 \
  --dpo_beta 0.5 \
  --epochs 1 \
  --label_smoothing 0.05 \
  --weight_decay 1e-5 \
  --max_grad_norm 1.0 \
  --freeze_n_blocks 8 \
  --reference_replay_data "${REPLAY}" \
  --sequence_column input \
  --reference_sft_weight 0.05 \
  --reference_eos_weight 0.15 \
  --eos_block_probability 0.5 \
  --block_conditional \
  --output_ema_decay 0.99 \
  --seed 42 \
  --output_dir "${OUTPUT_DIR}"

