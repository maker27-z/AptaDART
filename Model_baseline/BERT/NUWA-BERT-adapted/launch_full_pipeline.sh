#!/usr/bin/env bash
set -uo pipefail

PROJECT=/data5/zsf/RNA_code/Model_baselines/NUWA-BERT-adapted
OUTPUT="$PROJECT/out/ncrna_full"
PYTHON=/home/zsf/anaconda3/envs/aptamers/bin/python
TORCHRUN=/home/zsf/anaconda3/envs/aptamers/bin/torchrun
DATASET=/data4/zsf/RNA_datasets/0_200_hf_dataset/final_dataset
CHECKPOINT="$OUTPUT/checkpoint.pt"

mkdir -p "$OUTPUT"
cd "$PROJECT" || exit 1

train_status=1
for attempt in 1 2 3; do
    echo "training_attempt=$attempt started_at=$(date -Is)"
    resume_args=()
    if [[ -s "$CHECKPOINT" ]]; then
        resume_args=(--resume "$CHECKPOINT")
    fi
    CUDA_VISIBLE_DEVICES=1,2,4,5,6,7 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONPATH=. "$TORCHRUN" \
        --standalone --nproc_per_node=6 --master_port=29642 \
        train_ncrna_bert.py \
        --dataset_path "$DATASET" \
        --output_dir "$OUTPUT" \
        --batch_size 512 \
        --epochs 10 \
        --learning_rate 1e-5 \
        --warmup_steps 10000 \
        --mlm_prob_start 0.15 \
        --mlm_prob_end 0.50 \
        --save_every_steps 500 \
        --log_every_steps 20 \
        --num_workers 4 \
        --gradient_checkpointing \
        "${resume_args[@]}"
    train_status=$?
    echo "training_attempt=$attempt exit_status=$train_status ended_at=$(date -Is)"
    [[ $train_status -eq 0 ]] && break
    sleep 15
done

if [[ $train_status -ne 0 ]]; then
    echo "pipeline_status=TRAINING_FAILED" | tee "$OUTPUT/pipeline_status.txt"
    exit "$train_status"
fi

"$PYTHON" - "$CHECKPOINT" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location='cpu')
assert p.get('resume_epoch') == 10 and p.get('resume_batch') == 0, p
print('final_checkpoint_verified', {
    'epoch': p['epoch'], 'global_step': p['global_step'],
    'resume_epoch': p['resume_epoch'], 'architecture': p['architecture']})
PY

printf 'file\tseed\tcount\tgpu_sampling_seconds\twall_seconds\n' > "$OUTPUT/generation_times.tsv"
for run in 1 2 3; do
    case "$run" in
        1) seed=11 ;;
        2) seed=22 ;;
        3) seed=33 ;;
    esac
    result="$OUTPUT/NUWA${run}.txt"
    log="$OUTPUT/NUWA${run}.generation.log"
    timing="$OUTPUT/NUWA${run}.wall_time.txt"
    echo "generation_run=$run seed=$seed started_at=$(date -Is)"
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /usr/bin/time -f '%e' -o "$timing" \
        "$PYTHON" generate_ncrna_entropy.py \
        --checkpoint "$CHECKPOINT" \
        --length_index "$OUTPUT/train_valid_index.npz" \
        --output "$result" \
        --num_samples 5000 \
        --batch_size 512 \
        --seed "$seed" | tee "$log"
    gpu_seconds=$(sed -n 's/.*elapsed_seconds=\([0-9.]*\).*/\1/p' "$log")
    wall_seconds=$(cat "$timing")
    printf 'NUWA%s.txt\t%s\t5000\t%s\t%s\n' \
        "$run" "$seed" "$gpu_seconds" "$wall_seconds" >> "$OUTPUT/generation_times.tsv"
done

"$PYTHON" - "$OUTPUT" <<'PY'
from pathlib import Path
import sys
out = Path(sys.argv[1])
for run in (1, 2, 3):
    path = out / f'NUWA{run}.txt'
    seqs = path.read_text().splitlines()
    assert len(seqs) == 5000, (path, len(seqs))
    assert all(16 <= len(s) <= 200 and set(s) <= set('AUGC') for s in seqs)
    print(path.name, 'count', len(seqs), 'min', min(map(len, seqs)),
          'max', max(map(len, seqs)), 'unique_sequences', len(set(seqs)))
PY

echo "pipeline_status=COMPLETE completed_at=$(date -Is)" | tee "$OUTPUT/pipeline_status.txt"
