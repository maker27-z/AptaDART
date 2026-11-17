#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
PYTHON_PREFIX="$(cd "$(dirname "${PYTHON_BIN}")/.." && pwd)"
export LD_LIBRARY_PATH="${PYTHON_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "${ROOT}"
"${PYTHON_BIN}" -m compileall -q \
  main.py diffusion.py dataloader.py dataset.py metrics.py noise_schedule.py \
  tokenizer.py utils.py models reference_alignment/code \
  dpo_block_offline_finetune.py tests/smoke_imports.py
"${PYTHON_BIN}" tests/smoke_imports.py
"${PYTHON_BIN}" reference_alignment/code/continued_pretrain_reference.py --help >/dev/null
"${PYTHON_BIN}" dpo_block_offline_finetune.py --help >/dev/null
"${PYTHON_BIN}" reference_alignment/code/prepare_reference_dataset.py --help >/dev/null
"${PYTHON_BIN}" reference_alignment/code/export_ema_as_policy.py --help >/dev/null
printf 'AptaDART smoke tests: PASS\n'

