#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=/data5/zsf/RNA_code/Model_baselines/AptaDiff-adapted
PYTHON_BIN=/home/zsf/anaconda3/envs/aptadiff_repro/bin/python
DATASET_DIR=/data4/zsf/RNA_datasets/0_200_hf_dataset/final_dataset
OUTPUT_DIR=${REPO_DIR}/out/ncrna_full

cd "${REPO_DIR}/diffusion"
export CUDA_VISIBLE_DEVICES=1,2,4,5,7,9
export PYTHONPATH=..

exec "${PYTHON_BIN}" -m torch.distributed.launch \
  --nproc_per_node=6 \
  --master_port=29633 \
  train_ncrna.py \
  --dataset_path "${DATASET_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --batch_size 224 \
  --epochs 10 \
  --lr 0.0001 \
  --num_workers 4 \
  --max_len 200 \
  --save_every_steps 500 \
  --transformer_dim 512 \
  --transformer_heads 16 \
  --transformer_depth 12 \
  --transformer_blocks 1 \
  --transformer_local_heads 0 \
  --transformer_local_size 1 \
  --diffusion_steps 1000 \
  --amp
