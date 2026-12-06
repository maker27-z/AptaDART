# AptaDART

The directory contains three pre-training, DOP alignment and target-guided RNA evolution. The layout of the relevant modules and Hydra configuration required for the original implementation is as follows:

1. general RNA pretraining (`main.py`);
2. causal continued pretraining (`reference_alignment/code/continued_pretrain_reference.py`);
3. RL-based DPO alignment (`dpo_block_offline_finetune.py`).
4. target-guided RNA evolution (`ga_optimize.py`)

The repository contains code and the RNA vocabulary only. 

## Install dependencies
The code was tested on the following platform:

```bash
- Python 3.10;
- Ubuntu 22.04 LTS;
- PyTorch 2.2.2 with CUDA 12.1.
```

Create and activate a dedicated environment:

conda create -n aptadart python=3.10 -y
conda activate aptadart

Install PyTorch and the core dependencies required:

```bash

conda install -c pytorch -c nvidia \
  pytorch==2.2.2 \
  pytorch-cuda=12.1 -y

pip install \
  "lightning==2.5.0.post0" \
  "hydra-core==1.3.2" \
  "omegaconf==2.3.0" \
  "numpy==1.26.4" \
  "datasets==3.3.2" \
  "pyarrow==23.0.1" \
  "transformers==4.49.0" \
  "tokenizers==0.21.0" \
  "einops==0.8.1" \
  "fsspec==2024.2.0" \
  "huggingface-hub==0.36.2" \
  "tqdm==4.67.1" \
  "PyYAML==6.0.3" \
  "rich==13.7.1" \
  "torchmetrics==1.6.2"
```

The optional target-guided RNA evolution additionally requires Boltz,
Matplotlib, and ViennaRNA:

```bash
pip install \
  "boltz[cuda]==2.2.1" \
  "matplotlib==3.10.8" \
  "ViennaRNA==2.7.2"
```

git clone <repository-url> AptaDART
cd AptaDART
bash scripts/smoke_test.sh


## Quickstart

The executable shell templates accept the required input paths as positional
arguments and place outputs under `outputs/` by default.

### 1. General RNA pretraining

Train the block-diffusion model from random initialization using a Hugging Face
RNA dataset:

```bash
bash scripts/run_general_pretraining.sh /path/to/ncrna_hf_dataset
```

The dataset path must point to a Hugging Face dataset previously saved with
`datasets.save_to_disk`.

**Argument:**

- `ncrna_hf_dataset`: path to the general ncRNA pretraining dataset.

### 2. Aptamer-specific causal continued pretraining

Initialize CPT from the selected general-pretraining checkpoint:

```bash
bash scripts/run_aptamer_cpt.sh \
  /path/to/general_pretraining.ckpt \
  /path/to/aptamer_hf_dataset
```

**Arguments:**

- `general_pretraining.ckpt`: checkpoint produced by general RNA pretraining;
- `aptamer_hf_dataset`: Hugging Face `DatasetDict` containing `train` and
  `validation` splits.

The CPT script preserves the block-diffusion objective while conditioning each
block on its clean preceding blocks. The validation-selected checkpoint should
be exported as policy weights before DPO when EMA weights are used:

```bash
python reference_alignment/code/export_ema_as_policy.py \
  --checkpoint /path/to/selected_cpt.ckpt \
  --vocab vocab.txt \
  --output /path/to/cpt_ema_policy.ckpt \
  --model rna-small-89M \
  --ema-decay 0.99
```

### 3. Diffusion DPO alignment

Run offline diffusion DPO from the selected CPT policy checkpoint:

```bash
bash scripts/run_diffusion_dpo.sh \
  /path/to/cpt_ema_policy.ckpt \
  /path/to/chosen_train.fasta \
  /path/to/rejected_train.fasta \
  /path/to/train_replay.csv
```

**Arguments:**

- `cpt_ema_policy.ckpt`: validation-selected CPT checkpoint with EMA weights
  exported into the policy state;
- `chosen_train.fasta`: preferred aptamer sequences;
- `rejected_train.fasta`: length- and composition-matched rejected ncRNA
  sequences;
- `train_replay.csv`: aptamer replay dataset containing an `input` sequence
  column.

Each DPO pair consists of one preferred aptamer and one matched rejected ncRNA.
The preferred and rejected sequences are evaluated using paired diffusion
corruptions to reduce Monte Carlo variance.

## Generate RNA sequences

Generate 5,000 RNA candidates from a trained DPO checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python sample.py \
  -m rna-small-89M \
  -c /path/to/dpo_final.ckpt \
  -v vocab.txt \
  -l 208 \
  -b 8 \
  -T 128 \
  -p 0.95 \
  --temperature 1.0 \
  -n 5000 \
  -e 100 \
  -g 0 \
  -s 45 \
  -r 1 \
  -o ./gen_output/BD \
  2>&1 | tee BD.log
```

**Important options:**

- `-c`: model checkpoint;
- `-l`: model sequence-length setting;
- `-b`: block size in nucleotides;
- `-T`: number of diffusion sampling steps;
- `-p`: nucleus-sampling threshold;
- `--temperature`: sampling temperature;
- `-n`: total number of sampled candidates;
- `-e`: sampling batch size;
- `-g`: visible GPU index inside `CUDA_VISIBLE_DEVICES`;
- `-s`: random seed;
- `-r`: number of repeated sampling runs;
- `-o`: output prefix.

The sampler writes both cleaned and raw sequence files:

```text
./gen_output/BD.txt
./gen_output/BD_raw.txt
```

## Target-guided RNA evolution

The optional genetic-algorithm stage can refine generated RNA candidates using
a target-specific Boltz input template:

```bash
python ga_optimize.py \
  --input_file ./generation/generated_sequences.txt \
  --output_dir ./ga_output/RBD_output \
  --boltz_template_yaml ./configs/RBD.yaml \
  --boltz_output_root ./ga_output/RBD_output/ga_boltz2_hdock \
  --boltz_protein_chain_ids A \
  --boltz_output_format mmcif \
  --boltz_no_kernels \
  --worker_visible_devices 0,1,3
```

**Arguments:**

- `--input_file`: generated RNA sequence file used to initialize evolution;
- `--output_dir`: directory for optimized sequences, scores, and logs;
- `--boltz_template_yaml`: target-specific Boltz YAML template;
- `--boltz_output_root`: directory for Boltz structure-prediction outputs;
- `--boltz_protein_chain_ids`: protein-chain identifiers used for target
  scoring;
- `--boltz_output_format`: predicted-structure format, such as `mmcif`;
- `--boltz_no_kernels`: disable optional Boltz CUDA kernels when they are not
  available;
- `--worker_visible_devices`: comma-separated GPU identifiers assigned to
  parallel workers.

Target-specific YAML templates must define the protein target and any required
ligand, chain, or structural context. Generated candidates should be screened
and validated independently before experimental use.
