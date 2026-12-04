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

The directory contains three block diffusion stages, and the layout of the relevant modules and Hydra configuration required for the original implementation is as follows:

1. general RNA pretraining (`main.py`);
2. aptamer-specific causal continued pretraining
   (`reference_alignment/code/continued_pretrain_reference.py`);
3. offline block-conditional diffusion DPO
   (`dpo_block_offline_finetune.py`).

The repository contains code and the RNA vocabulary only. 

## Environment

Conda environment:

```bash
conda activate aptamer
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
  /path/to/cpt.ckpt \
  /path/to/chosen_train.fasta \
  /path/to/rejected_train.fasta \
```

## Generate
```bash
python sample.py \
  -m rna-small-89M \
  -c ./dpo_final.ckpt \
  -v vocab.txt \
  -l 208 \
  -b 8 \
  -T 128 \
  -p 0.95 \
  -n 5000 \
  -e 100 \
  -g 0 \
  -s 45 \
  -r 1 \
  -o ./gen_output/BD  \
  2>&1 | tee BD.log
```

## Target-guided RNA envolution
```bash
pyhon ga_optimize.py   \
   --input_file ./generation/BD.txxt \
   --output_dir ./ga_output/RBD_output/ \
   --boltz_template_yaml ./configs/RBD.yaml \
   --boltz_output_root ./ga_output/RBD_output/ga_boltz2_hdock  \
  --boltz_protein_chain_ids A \
  --boltz_output_format mmcif \
  --boltz_no_kernels \
  --worker_visible_devices 0,1,3 
```
