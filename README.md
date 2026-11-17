# AptaDART block-diffusion training code

## File structure

```
AptaDART/
├── main.py
├── diffusion.py
├── dataloader.py
├── dataset.py
├── metrics.py
├── noise_schedule.py
├── tokenizer.py
├── utils.py
├── sample.py
├── vocab.txt
├── dpo_block_offline_finetune.py
├── models/
│   ├── __init__.py
│   ├── dit.py
│   └── ema.py
├── configs/
│   ├── config.yaml
│   ├── sample.yaml
│   ├── algo/
│   ├── callbacks/
│   ├── data/
│   ├── lr_scheduler/
│   ├── model/
│   ├── noise/
│   └── strategy/
├── reference_alignment/
│   ├── __init__.py
│   └── code/
│       ├── __init__.py
│       ├── continued_pretrain_reference.py
│       ├── export_ema_as_policy.py
│       └── prepare_reference_dataset.py
├── scripts/
│   ├── run_general_pretraining.sh
│   ├── run_aptamer_cpt.sh
│   ├── run_diffusion_dpo.sh
│   └── smoke_test.sh
├── tests/
│   └── smoke_imports.py
├── README.md
└── BLOCKDIFFUSION_TRAINING_GUIDE.md
```

This directory contains the three BlockDiffusion stages copied from
`SoftMol-main` while preserving the relative module and Hydra configuration
layout required by the original implementation:

1. general RNA pretraining (`main.py`);
2. aptamer-specific causal continued pretraining
   (`reference_alignment/code/continued_pretrain_reference.py`);
3. offline block-conditional diffusion DPO
   (`dpo_block_offline_finetune.py`).

The repository contains code and the RNA vocabulary only. Training datasets and
large checkpoints are supplied  through the command-line arguments in `scripts/`.

## Environment

The copied code was smoke-tested with the existing `softmol` Conda environment:

```bash
conda activate softmol
cd /xxx/xxx/xxx/AptaDART
```

Run the local smoke checks with:

```bash
bash scripts/smoke_test.sh
```

## Training stages

The executable templates expose their required input paths as positional
arguments and keep all outputs below `outputs/` by default.

```bash
# 1. General pretraining from random initialization
bash scripts/run_general_pretraining.sh /path/to/hf_dataset

# 2. Aptamer-specific causal CPT from a general-pretraining checkpoint
bash scripts/run_aptamer_cpt.sh \
  /path/to/general_pretraining.ckpt \
  /path/to/aptamer_hf_dataset

# 3. Diffusion DPO from the selected CPT/EMA-policy checkpoint
bash scripts/run_diffusion_dpo.sh \
  /path/to/cpt_ema_policy.ckpt \
  /path/to/chosen_train.fasta \
  /path/to/rejected_train.fasta \
  /path/to/train_replay.csv
```

The CPT dataset must be a Hugging Face `DatasetDict` saved with
`datasets.save_to_disk` and contain `train` plus `validation` (or `valid`/`test`)
splits. The DPO CSV replay file uses the `input` sequence column.

`reference_alignment/code/prepare_reference_dataset.py` builds a deterministic
9:1 aptamer split from FASTA, and
`reference_alignment/code/export_ema_as_policy.py` converts a CPT checkpoint's
EMA weights into policy weights before DPO.

