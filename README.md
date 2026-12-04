# AptaDART block-diffusion training code

The directory contains three pre-training, DOP alignment and target-guided RNA evolution. The layout of the relevant modules and Hydra configuration required for the original implementation is as follows:

1. general RNA pretraining (`main.py`);
2. causal continued pretraining (`reference_alignment/code/continued_pretrain_reference.py`);
3. RL-based DPO alignment (`dpo_block_offline_finetune.py`).
4. target-guided RNA evolution (`ga_optimize.py`)

The repository contains code and the RNA vocabulary only. 

## Install dependencies
First, download the repository and install dependencies.

python=3.10

System: Ubuntu 22.04.4

```bash

pip install torch==2.2.2
pip install \
  "boltz[cuda]==2.2.1" \
  "matplotlib==3.10.8" \
  "ViennaRNA==2.7.2"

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

# 3. RL-based DPO from the selected CPT/EMA-policy checkpoint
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

## Target-guided RNA envolution from generated results

```bash
pyhon ga_optimize.py   \
   --input_file ./generation/[dataset] \
   --output_dir ./ga_output/RBD_output/ \
   --boltz_template_yaml ./configs/RBD.yaml \
   --boltz_output_root ./ga_output/RBD_output/ga_boltz2_hdock  \
   --boltz_protein_chain_ids A \
   --boltz_output_format mmcif \
   --boltz_no_kernels \
   --worker_visible_devices 0,1,3 
```
