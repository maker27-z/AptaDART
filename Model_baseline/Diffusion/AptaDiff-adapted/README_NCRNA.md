# AptaDiff diffusion-only ncRNA adaptation

This adaptation retains only AptaDiff's multinomial discrete diffusion and
Transformer denoiser. It removes the VAE, latent conditioning, GMM, Bayesian
optimisation, SELEX parsing and affinity-related code.

The training data is read directly from a Hugging Face dataset saved to disk.
Sequences are converted to the RNA alphabet `A/U/G/C`; rows containing other
symbols are excluded. Same-length batches allow one model to train on lengths
1 through 200 without adding a padding category to the diffusion alphabet.

Example multi-GPU launch:

```bash
cd /data5/zsf/RNA_code/Model_baselines/AptaDiff-adapted/diffusion
CUDA_VISIBLE_DEVICES=1,2,4,8,9 PYTHONPATH=.. \
  torchrun --standalone --nproc_per_node=5 train_ncrna.py \
  --dataset_path /data4/zsf/RNA_datasets/0_200_hf_dataset/final_dataset \
  --output_dir /data5/zsf/RNA_code/Model_baselines/AptaDiff-adapted/out/ncrna \
  --batch_size 32 \
  --epochs 10
```

Sampling uses an explicit sequence length:

```bash
PYTHONPATH=.. python sample_ncrna.py \
  --checkpoint ../out/ncrna/checkpoint.pt \
  --output DF1.txt --length 100 --seed 1 --num_samples 5000
```
