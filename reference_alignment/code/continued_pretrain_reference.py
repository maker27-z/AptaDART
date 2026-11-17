#!/usr/bin/env python3
"""Standard diffusion continued pretraining from a SoftMol checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import lightning as L
import omegaconf
import torch
from hydra import compose, initialize_config_dir

import dataloader
import diffusion
from models.ema import ExponentialMovingAverage


class ReferenceDiffusion(diffusion.Diffusion):
    """Diffusion model with optional EOS emphasis only in the training loss."""

    eos_loss_weight = 1.0
    causal_block_training = False

    def _causal_block_loss(self, x0, attention_mask):
        """Match training corruption to sequential block-diffusion sampling.

        For one randomly selected valid block per sequence, preceding blocks are
        clean context, the selected block is noised at one shared diffusion
        time, and all later blocks are masked.  Loss is evaluated only on the
        selected block.  This avoids both future-block leakage and the old
        mismatch where per-block times were corrupted but only block zero's
        sigma was supplied to the network.
        """
        input_tokens, output_tokens, attention_mask = self._maybe_sub_sample(
            x0, attention_mask.clone()
        )
        if output_tokens is not None:
            raise ValueError("causal block diffusion is not valid for AR parameterization")

        batch, length = input_tokens.shape
        block_size = int(self.block_size)
        positions = torch.arange(length, device=input_tokens.device)[None, :]
        block_ids = positions // block_size
        valid_tokens = attention_mask.sum(dim=1).long().clamp_min(1)
        valid_blocks = ((valid_tokens + block_size - 1) // block_size).clamp_min(1)
        active_block = (
            torch.rand(batch, device=input_tokens.device) * valid_blocks
        ).long()
        active = block_ids == active_block[:, None]
        prefix = block_ids < active_block[:, None]

        eps_min = float(self.sampling_eps_min.detach().cpu())
        eps_max = float(self.sampling_eps_max.detach().cpu())
        t = torch.rand(batch, 1, device=input_tokens.device)
        t = t * (eps_max - eps_min) + eps_min
        loss_scale, p = self.noise(t)
        sigma = self._sigma_from_p(p)
        if self.mdlm_loss_scale:
            sigma, dsigma = self.noise.total_noise(t), self.noise.rate_noise(t)
            p = 1 - torch.exp(-sigma)
            loss_scale = -(dsigma / torch.expm1(sigma))

        corrupt_active = (torch.rand_like(input_tokens, dtype=torch.float32) <= p)
        xt = torch.full_like(input_tokens, self.mask_index)
        xt = torch.where(prefix, input_tokens, xt)
        xt = torch.where(active & ~corrupt_active, input_tokens, xt)
        if self.ignore_bos:
            xt[:, 0] = input_tokens[:, 0]

        # The BD backbone is trained on [noisy stream, clean teacher stream].
        # Its built-in block-diffusion attention mask exposes only preceding
        # clean blocks to each noisy-block query, so this does not leak the
        # current or future clean targets.
        x_input = torch.cat((xt, input_tokens), dim=-1) if self.cross_attn else xt
        model_output = self.forward(x_input, sigma=sigma)
        log_p_theta = torch.gather(
            model_output, dim=-1, index=input_tokens[:, :, None]
        ).squeeze(-1)
        loss = loss_scale * log_p_theta
        token_mask = attention_mask * active.to(attention_mask.dtype)
        if self.ignore_bos:
            token_mask[:, 0] = 0
        nlls = loss * token_mask
        token_nll = nlls.sum() / token_mask.sum().clamp_min(1.0)
        return diffusion.Loss(loss=token_nll, nlls=nlls, token_mask=token_mask)

    def _loss(self, x0, attention_mask, t=None, sampling_eps_min=None,
              sampling_eps_max=None):
        if self.causal_block_training and t is None:
            return self._causal_block_loss(x0, attention_mask)
        return super()._loss(
            x0, attention_mask, t=t,
            sampling_eps_min=sampling_eps_min,
            sampling_eps_max=sampling_eps_max,
        )

    def training_step(self, batch, batch_idx):
        del batch_idx
        losses = self._loss(batch["input_ids"], batch["attention_mask"])
        self.metrics.train_nlls.update(losses.nlls, losses.token_mask)
        if self.eos_loss_weight > 1.0:
            eos = (batch["input_ids"] == self.tokenizer.eos_token_id).to(losses.nlls.dtype)
            weights = 1.0 + (self.eos_loss_weight - 1.0) * eos
            weighted_mask = losses.token_mask * weights
            train_loss = (losses.nlls * weights).sum() / weighted_mask.sum().clamp_min(1.0)
        else:
            train_loss = losses.loss
        self.log("trainer/loss", train_loss.item(), on_step=True, on_epoch=False, sync_dist=True)
        return train_loss


def register_resolvers():
    for name, fn in {
        "cwd": os.getcwd,
        "device_count": torch.cuda.device_count,
        "eval": eval,
        "div_up": lambda x, y: (x + y - 1) // y,
    }.items():
        try:
            omegaconf.OmegaConf.register_new_resolver(name, fn)
        except ValueError:
            pass


class MetricWriter(L.Callback):
    def __init__(self, path: Path):
        self.path = path

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        row = {"epoch": int(trainer.current_epoch), "global_step": int(trainer.global_step)}
        for key, value in trainer.callback_metrics.items():
            if key.startswith("val/"):
                row[key] = float(value.detach().cpu()) if hasattr(value, "detach") else float(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


class FullDiffusionInterval(L.Callback):
    """Prevent checkpoint-level t=1 clipping from overriding full diffusion training."""

    def __init__(self, eps_min: float = 1e-3, eps_max: float = 1.0):
        self.eps_min = float(eps_min)
        self.eps_max = float(eps_max)

    def _apply(self, module):
        device = module.device
        module.sampling_eps_min = torch.tensor(self.eps_min, device=device)
        module.sampling_eps_max = torch.tensor(self.eps_max, device=device)

    def on_fit_start(self, trainer, pl_module):
        self._apply(pl_module)
        print(f"forced_full_diffusion_interval=[{self.eps_min}, {self.eps_max}]")

    def on_train_epoch_start(self, trainer, pl_module):
        self._apply(pl_module)

    def on_validation_epoch_start(self, trainer, pl_module):
        self._apply(pl_module)


class FixedLearningRate(L.Callback):
    """Apply the requested LR after Lightning restores optimizer state."""

    def __init__(self, learning_rate: float):
        self.learning_rate = float(learning_rate)

    def _apply(self, trainer):
        for optimizer in trainer.optimizers:
            for group in optimizer.param_groups:
                group["lr"] = self.learning_rate

    def on_fit_start(self, trainer, pl_module):
        self._apply(trainer)
        print(f"forced_optimizer_lr={self.learning_rate}")

    def on_train_epoch_start(self, trainer, pl_module):
        self._apply(trainer)


def build_config(args):
    register_resolvers()
    cfg_dir = str((PROJECT_ROOT / "configs").resolve())
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name="config", overrides=[f"model={args.model}", "mode=train"])
    cfg.seed = args.seed
    cfg.block_size = 8
    cfg.model.length = 208
    cfg.data.dataset_path = str(args.dataset.resolve())
    cfg.data.rna_path = str(args.dataset.resolve())
    cfg.data.smiles_path = str(args.dataset.resolve())
    cfg.data.tokenizer_name_or_path = str(args.vocab.resolve())
    cfg.loader.global_batch_size = args.batch_size
    cfg.loader.eval_global_batch_size = args.eval_batch_size
    cfg.loader.batch_size = args.batch_size
    cfg.loader.eval_batch_size = args.eval_batch_size
    cfg.loader.num_workers = args.num_workers
    cfg.optim.lr = args.learning_rate
    cfg.optim.weight_decay = args.weight_decay
    cfg.training.ema = args.ema_decay
    cfg.training.sampling_eps_min = 1e-3
    cfg.training.sampling_eps_max = 1.0
    cfg.training.sampling_eps = 1e-3
    # The source checkpoint contains a learned clipped interval [1, 1]. That
    # interval is useful for its original likelihood search but would reduce
    # continued pretraining to only the last denoising endpoint.
    cfg.algo.var_min = False
    cfg.trainer.devices = 1
    cfg.trainer.num_nodes = 1
    cfg.trainer.accumulate_grad_batches = 1
    cfg.trainer.gradient_clip_val = args.max_grad_norm
    cfg.trainer.precision = args.precision
    cfg.trainer.max_steps = -1
    cfg.trainer.val_check_interval = 1.0
    cfg.trainer.num_sanity_val_steps = 0
    cfg.checkpointing.resume_from_ckpt = False
    cfg.checkpointing.resume_ckpt_path = None
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--resume-ckpt", type=Path)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-epochs", type=int, required=True)
    ap.add_argument("--learning-rate", type=float, default=3e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--model", default="rna-small-89M")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--eos-loss-weight", type=float, default=1.0)
    ap.add_argument("--causal-block-training", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(args.seed, workers=True)
    cfg = build_config(args)
    tokenizer = dataloader.get_tokenizer(cfg)
    train_loader, valid_loader = dataloader.get_dataloaders(cfg, tokenizer)
    load_path = args.resume_ckpt if args.resume_ckpt else args.init_ckpt
    model = ReferenceDiffusion.load_from_checkpoint(
        str(load_path), tokenizer=tokenizer, config=cfg, strict=False,
        weights_only=False, map_location="cpu"
    )
    model.eos_loss_weight = float(args.eos_loss_weight)
    model.causal_block_training = bool(args.causal_block_training)
    if model.ema is not None:
        if args.resume_ckpt is None:
            # Start a fresh adaptation EMA from the loaded policy weights;
            # do not inherit the pretraining run's long-memory EMA state.
            model.ema = ExponentialMovingAverage(model._get_parameters(), decay=args.ema_decay)
        else:
            model.ema.decay = args.ema_decay
    model.sampling_eps_min = torch.tensor(1e-3)
    model.sampling_eps_max = torch.tensor(1.0)
    ckpt_cb = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=str(args.output_dir / "checkpoints"),
        filename="cpt-epoch{epoch:02d}-step{step}",
        save_top_k=-1,
        save_last=True,
        every_n_epochs=1,
        save_on_train_epoch_end=False,
        auto_insert_metric_name=False,
    )
    trainer = L.Trainer(
        default_root_dir=str(args.output_dir), accelerator="gpu", devices=1,
        max_epochs=args.max_epochs, max_steps=-1, precision=args.precision,
        gradient_clip_val=args.max_grad_norm, log_every_n_steps=10,
        num_sanity_val_steps=0, val_check_interval=1.0,
        callbacks=[
            FullDiffusionInterval(1e-3, 1.0),
            FixedLearningRate(args.learning_rate),
            ckpt_cb,
            MetricWriter(args.output_dir / "validation_metrics.jsonl"),
        ],
        logger=False,
    )
    if args.validate_only:
        metrics = trainer.validate(model, dataloaders=valid_loader, verbose=True)
        (args.output_dir / "validation_only.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(metrics, indent=2))
        return
    print(f"init={args.init_ckpt} resume={args.resume_ckpt} max_epochs={args.max_epochs}")
    print(f"block_size=8 length=208 lr={args.learning_rate} clip={args.max_grad_norm}")
    print(f"eos_loss_weight={args.eos_loss_weight} ema_decay={args.ema_decay}")
    print(f"causal_block_training={args.causal_block_training}")
    trainer.fit(
        model, train_loader, valid_loader,
        ckpt_path=str(args.resume_ckpt) if args.resume_ckpt else None,
    )
    print(f"saved={ckpt_cb.last_model_path}")


if __name__ == "__main__":
    main()
