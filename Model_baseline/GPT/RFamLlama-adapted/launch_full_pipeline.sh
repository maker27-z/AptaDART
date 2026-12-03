#!/usr/bin/env bash
set -uo pipefail

PROJECT=/data5/zsf/RNA_code/Model_baselines/RFamLlama-adapted
OUTPUT="$PROJECT/out/ncrna_full"
PYTHON=/home/zsf/anaconda3/envs/aptamers/bin/python
TORCHRUN=/home/zsf/anaconda3/envs/aptamers/bin/torchrun
DATASET=/data4/zsf/RNA_datasets/0_200_hf_dataset/final_dataset_backup_with_N_20261111
CHECKPOINT="$OUTPUT/checkpoint.pt"
GPU_IDS=(4 5 6 7 8 9)

mkdir -p "$OUTPUT"
cd "$PROJECT" || exit 1

wait_for_gpu_health() {
    while true; do
        mapfile -t gpu_memory < <(
            nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)
        safe=1
        snapshot=()
        if [[ ${#gpu_memory[@]} -lt 10 ]]; then
            safe=0
        else
            for gpu in "${GPU_IDS[@]}"; do
                used=${gpu_memory[$gpu]}
                snapshot+=("${gpu}:${used}")
                (( used >= 4000 )) && safe=0
            done
        fi
        if (( safe == 1 )) && CUDA_VISIBLE_DEVICES=4,5,6,7,8,9 "$PYTHON" - <<'PY'
import torch
assert torch.cuda.device_count() == 6
for device in range(6):
    torch.cuda.set_device(device)
    torch.empty(1, device='cuda')
print('cuda_health_ok')
PY
        then
            echo "gpu_health_ok_at=$(date -Is) memory_mib=${snapshot[*]}"
            return 0
        fi
        echo "gpu_health_wait_at=$(date -Is) memory_mib=${snapshot[*]}"
        sleep 60
    done
}

wait_for_gpu_health
train_status=1
for attempt in 1 2 3; do
    echo "training_attempt=$attempt started_at=$(date -Is)"
    resume_args=()
    if [[ -s "$CHECKPOINT" ]]; then
        resume_args=(--resume "$CHECKPOINT")
    fi
    CUDA_VISIBLE_DEVICES=4,5,6,7,8,9 PYTHONPATH=. "$TORCHRUN" \
        --standalone --nproc_per_node=6 --master_port=29646 \
        train_ncrna_llama.py \
        --dataset_path "$DATASET" \
        --output_dir "$OUTPUT" \
        --batch_size 64 \
        --epochs 20 \
        --learning_rate 3e-4 \
        --weight_decay 0.1 \
        --save_every_steps 500 \
        --log_every_steps 50 \
        --num_workers 4 \
        --gradient_checkpointing \
        "${resume_args[@]}"
    train_status=$?
    echo "training_attempt=$attempt exit_status=$train_status ended_at=$(date -Is)"
    [[ $train_status -eq 0 ]] && break
    sleep 120
    wait_for_gpu_health
done

if [[ $train_status -ne 0 ]]; then
    echo "pipeline_status=TRAINING_FAILED" | tee "$OUTPUT/pipeline_status.txt"
    exit "$train_status"
fi

"$PYTHON" - "$CHECKPOINT" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location='cpu')
assert p.get('resume_epoch') == 20 and p.get('resume_batch') == 0, p
assert p.get('epoch') == 19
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
    result="$OUTPUT/RFamLlama${run}.txt"
    log="$OUTPUT/RFamLlama${run}.generation.log"
    timing="$OUTPUT/RFamLlama${run}.wall_time.txt"
    echo "generation_run=$run seed=$seed started_at=$(date -Is)"
    CUDA_VISIBLE_DEVICES=9 PYTHONPATH=. /usr/bin/time -f '%e' -o "$timing" \
        "$PYTHON" generate_ncrna_llama.py \
        --checkpoint "$CHECKPOINT" \
        --output "$result" \
        --num_samples 5000 \
        --batch_size 512 \
        --seed "$seed" \
        --min_length 16 --max_length 200 \
        --temperature 1.0 | tee "$log"
    gpu_seconds=$(sed -n 's/.*elapsed_seconds=\([0-9.]*\).*/\1/p' "$log")
    wall_seconds=$(cat "$timing")
    printf 'RFamLlama%s.txt\t%s\t5000\t%s\t%s\n' \
        "$run" "$seed" "$gpu_seconds" "$wall_seconds" >> "$OUTPUT/generation_times.tsv"
done

"$PYTHON" - "$OUTPUT" <<'PY'
from pathlib import Path
import sys
out = Path(sys.argv[1])
for run in (1, 2, 3):
    path = out / f'RFamLlama{run}.txt'
    seqs = path.read_text().splitlines()
    assert len(seqs) == 5000, (path, len(seqs))
    assert all(16 <= len(s) <= 200 and set(s) <= set('AUGC') for s in seqs)
    print(path.name, 'count', len(seqs), 'min', min(map(len, seqs)),
          'max', max(map(len, seqs)), 'unique_sequences', len(set(seqs)))
PY

echo "pipeline_status=COMPLETE completed_at=$(date -Is)" | tee "$OUTPUT/pipeline_status.txt"
