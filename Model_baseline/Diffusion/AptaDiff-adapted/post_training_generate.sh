#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=/data5/zsf/RNA_code/Model_baselines/AptaDiff-adapted
OUTPUT_DIR=${REPO_DIR}/out/ncrna_full
PYTHON_BIN=/home/zsf/anaconda3/envs/aptadiff_repro/bin/python
TRAIN_PID_FILE=${OUTPUT_DIR}/train.pid
STATUS_FILE=${OUTPUT_DIR}/pipeline_status.txt
TIMES_FILE=${OUTPUT_DIR}/generation_times.tsv

echo "waiting_for_training" > "${STATUS_FILE}"
TRAIN_PID=$(tr -dc '0-9' < "${TRAIN_PID_FILE}")
while kill -0 "${TRAIN_PID}" 2>/dev/null; do
  sleep 60
done

CHECKPOINT=${OUTPUT_DIR}/checkpoint.pt
if [[ ! -s "${CHECKPOINT}" ]]; then
  echo "failed: checkpoint.pt missing after training" > "${STATUS_FILE}"
  exit 1
fi

FINAL_EPOCH=$("${PYTHON_BIN}" -c \
  "import torch; print(torch.load('${CHECKPOINT}', map_location='cpu')['epoch'])")
if [[ "${FINAL_EPOCH}" != "9" ]]; then
  echo "failed: training stopped at epoch ${FINAL_EPOCH}, expected 9" > "${STATUS_FILE}"
  exit 1
fi

echo -e "file\tseed\tcount\tlength\tmodel_gpu_seconds\twall_seconds" > "${TIMES_FILE}"
echo "generating" > "${STATUS_FILE}"
cd "${REPO_DIR}/diffusion"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=..

for item in DF1:11 DF2:22 DF3:33; do
  name=${item%%:*}
  seed=${item##*:}
  stdout_file=${OUTPUT_DIR}/${name}.generation.log
  wall_file=${OUTPUT_DIR}/${name}.wall_time.txt
  /usr/bin/time -f '%e' -o "${wall_file}" \
    "${PYTHON_BIN}" sample_ncrna_variable.py \
      --checkpoint "${CHECKPOINT}" \
      --length_index "${OUTPUT_DIR}/train_valid_index.npz" \
      --output "${OUTPUT_DIR}/${name}.txt" \
      --num_samples 5000 \
      --batch_size 512 \
      --seed "${seed}" > "${stdout_file}" 2>&1
  model_seconds=$(sed -n 's/.*elapsed_seconds=\([0-9.]*\).*/\1/p' "${stdout_file}" | tail -1)
  wall_seconds=$(tail -1 "${wall_file}")
  echo -e "${name}.txt\t${seed}\t5000\tempirical_16-200\t${model_seconds}\t${wall_seconds}" >> "${TIMES_FILE}"
done

echo "complete" > "${STATUS_FILE}"
