#!/usr/bin/env python3
"""Offline DPO-style fine-tuning for SoftMol's BD3LM RNA model.

BD3LM is a discrete diffusion model rather than an autoregressive LM.  Its
per-sequence DPO score is therefore the negative mean denoising NELBO.  Policy
and reference are evaluated at the same diffusion time on the exact same
corrupted tokens, which avoids adding unrelated Monte-Carlo noise to the DPO
margin. Positive sequences are ``chosen`` and negative sequences ``rejected``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import omegaconf
import torch
import torch.nn.functional as F
import yaml
from hydra import compose, initialize_config_dir
from torch.optim import AdamW
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import dataloader  # noqa: E402
import diffusion  # noqa: E402

DEFAULT_CKPT = str(ROOT / "checkpoints" / "best.ckpt")
DEFAULT_VOCAB = str(ROOT / "vocab.txt")
DEFAULT_OUT = str(ROOT / "outputs" / "dpo")


@dataclass(frozen=True)
class Pair:
    chosen: str
    rejected: str


@dataclass
class Corruption:
    x0: torch.Tensor
    x_input: torch.Tensor
    sigma: torch.Tensor
    loss_scale: torch.Tensor
    mask: torch.Tensor


def normalize_rna(value: str) -> str:
    seq = "".join(str(value).split()).upper().replace("T", "U")
    bad = set(seq) - set("ACGUN")
    if not seq or bad:
        raise ValueError(f"invalid RNA symbols: {sorted(bad)}")
    return seq


def load_sequences(path: str, column: str | None) -> list[str]:
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"RNA dataset not found: {source}")
    suffix = source.suffix.lower()
    raw: list[str] = []
    if suffix in {".fa", ".fasta", ".fna", ".fas"}:
        current: list[str] = []
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    raw.append("".join(current)); current = []
            else:
                current.append(line)
        if current:
            raw.append("".join(current))
    elif suffix in {".csv", ".tsv"}:
        with source.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, delimiter="\t" if suffix == ".tsv" else ",")
            if not reader.fieldnames:
                raise ValueError(f"dataset has no header: {source}")
            if column is None:
                lookup = {name.lower(): name for name in reader.fieldnames}
                column = next((lookup[x] for x in ("sequence", "seq", "rna", "rna_sequence") if x in lookup), None)
            if column not in reader.fieldnames:
                raise ValueError(f"sequence column {column!r} not found; available={reader.fieldnames}")
            raw = [row[column] for row in reader]
    else:
        raw = [x.strip() for x in source.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
        if raw and raw[0].lower() in {"sequence", "seq", "rna", "rna_sequence"}:
            raw = raw[1:]
    result = []
    for i, item in enumerate(raw, 1):
        try:
            result.append(normalize_rna(item))
        except ValueError as exc:
            raise ValueError(f"invalid record {i} in {source}: {exc}") from exc
    if not result:
        raise ValueError(f"no RNA sequences found in {source}")
    return result


def gc(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq)


def make_pairs(pos: Sequence[str], neg: Sequence[str], strategy: str, seed: int) -> list[Pair]:
    if len(pos) != len(neg):
        raise ValueError(f"positive/negative counts must match after filtering: {len(pos)} != {len(neg)}")
    chosen, rejected = list(pos), list(neg)
    if strategy == "shuffle":
        rng = random.Random(seed); rng.shuffle(chosen); rng.shuffle(rejected)
    elif strategy == "length_gc":
        remaining, rejected = rejected, []
        for p in chosen:
            i = min(range(len(remaining)), key=lambda j: (abs(len(p)-len(remaining[j])), abs(gc(p)-gc(remaining[j])), remaining[j]))
            rejected.append(remaining.pop(i))
    return [Pair(a, b) for a, b in zip(chosen, rejected)]


def register_resolvers() -> None:
    for name, fn in {"cwd": os.getcwd, "device_count": torch.cuda.device_count,
                     "eval": eval, "div_up": lambda x, y: (x+y-1)//y}.items():
        try:
            omegaconf.OmegaConf.register_new_resolver(name, fn)
        except ValueError:
            pass


def build_config(args):
    register_resolvers()
    with initialize_config_dir(config_dir=str((ROOT / "configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=[f"model={args.model}", "mode=train"])
    cfg.data.tokenizer_name_or_path = str(Path(args.vocab_path).expanduser())
    cfg.loader.batch_size = cfg.loader.eval_batch_size = args.batch_size
    cfg.loader.global_batch_size = cfg.loader.eval_global_batch_size = args.batch_size
    cfg.trainer.devices = cfg.trainer.num_nodes = cfg.trainer.accumulate_grad_batches = 1
    return cfg


def resolve_checkpoint(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_dir():
        for name in ("best.ckpt", "last.ckpt"):
            if (path / name).is_file():
                return (path / name).resolve()
        found = sorted(path.glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if found:
            return found[0].resolve()
    elif path.is_file():
        return path.resolve()
    raise FileNotFoundError(f"checkpoint or checkpoint directory not found: {path}")


def device_from(value: str, primary=None) -> torch.device:
    if value == "same":
        return primary
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value.isdigit():
        value = f"cuda:{value}"
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable: {result}")
    return result


def load_model(path, tokenizer, cfg, device, from_ema):
    model = diffusion.Diffusion.load_from_checkpoint(
        str(path), tokenizer=tokenizer, config=cfg, strict=False,
        weights_only=False, map_location="cpu").to(device)
    if from_ema and model.ema is not None:
        model.ema.move_shadow_params_to_device(device)
        model.ema.copy_to(model._get_parameters())
    model.ema = None
    return model


def freeze(model, count: int, embedding: bool) -> tuple[int, int]:
    blocks = model.backbone.blocks
    if count > len(blocks):
        raise ValueError(f"freeze_n_blocks={count}, but model only has {len(blocks)} blocks")
    for block in blocks[:count]:
        block.requires_grad_(False)
    if embedding:
        model.backbone.vocab_embed.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if not trainable:
        raise ValueError("all policy parameters are frozen")
    return trainable, total

def encode(seqs, tok, length, device):
    rows = []

    for seq in seqs:
        ids = [
            tok.bos_token_id,
            *tok.encode(
                seq,
                add_special_tokens=False,
            ),
            tok.eos_token_id,
        ]

        if len(ids) > length:
            raise ValueError(
                f"RNA length {len(seq)} "
                f"exceeds capacity {length-2}"
            )

        rows.append(
            ids
            + [tok.pad_token_id]
            * (length-len(ids))
        )

    x0 = torch.tensor(
        rows,
        dtype=torch.long,
        device=device,
    )

    score_mask = (
        x0.ne(tok.pad_token_id)
        & x0.ne(tok.bos_token_id)
        & x0.ne(tok.eos_token_id)
    )

    return x0, score_mask

# def encode(seqs, tok, length, device):
#     rows = []
#     for seq in seqs:
#         ids = [tok.bos_token_id, *tok.encode(seq, add_special_tokens=False), tok.eos_token_id]
#         if len(ids) > length:
#             raise ValueError(f"RNA length {len(seq)} exceeds capacity {length-2}")
#         rows.append(ids + [tok.pad_token_id] * (length-len(ids)))
#     x0 = torch.tensor(rows, dtype=torch.long, device=device)
#     return x0, x0.ne(tok.pad_token_id)


def corrupt(
        model,
        x0,
        mask,
        paired: bool = False,
        sampling_eps_min: float | None = None,
        sampling_eps_max: float | None = None) -> Corruption:
    model_lo = float(model.sampling_eps_min) if hasattr(model, "sampling_eps_min") else 1e-3
    model_hi = float(model.sampling_eps_max) if hasattr(model, "sampling_eps_max") else 1.0
    lo = model_lo if sampling_eps_min is None else float(sampling_eps_min)
    hi = model_hi if sampling_eps_max is None else float(sampling_eps_max)
    if not 0 < lo <= hi <= 1:
        raise ValueError(f"invalid DPO corruption interval: [{lo}, {hi}]")

    if paired:
        if x0.shape[0] % 2:
            raise ValueError("paired corruption requires chosen+rejected batch halves")
        half = x0.shape[0] // 2
        pair_t = model._sample_t((half, x0.shape[1]), x0.device, lo, hi)
        t = torch.cat((pair_t, pair_t), dim=0)
        scale, p = model.noise(t)

        # Generate one valid corruption mask for the chosen half, including
        # q_xt's optional block-level resampling, and reuse exactly those mask
        # positions for the corresponding rejected sequences.  The clean
        # tokens differ, but t and the stochastic corruption are paired.
        chosen_x0, rejected_x0 = x0[:half], x0[half:]
        chosen_xt = model.q_xt(
            chosen_x0,
            p[:half],
            sampling_eps_min=lo,
            sampling_eps_max=hi)
        shared_move_indices = chosen_xt.eq(model.mask_index)
        rejected_xt = torch.where(
            shared_move_indices,
            torch.full_like(rejected_x0, model.mask_index),
            rejected_x0)
        xt = torch.cat((chosen_xt, rejected_xt), dim=0)
    else:
        t = model._sample_t(x0.shape, x0.device, lo, hi)
        scale, p = model.noise(t)
        xt = model.q_xt(
            x0,
            p,
            sampling_eps_min=lo,
            sampling_eps_max=hi)

    sigma = model._sigma_from_p(p[:, 0].unsqueeze(-1))
    if model.ignore_bos:
        xt[:, 0] = x0[:, 0]; mask = mask.clone(); mask[:, 0] = False
    x_input = torch.cat((xt, x0), dim=-1) if model.cross_attn else xt
    return Corruption(x0, x_input, sigma, scale, mask)


def corrupt_generation_block(
        model,
        x0,
        mask,
        sampling_eps_min: float,
        sampling_eps_max: float) -> Corruption:
    """Corrupt and score one generation block per preference pair.

    SoftMol samples left-to-right by blocks: earlier blocks are already
    finalized while the current block is denoised. This corruption mirrors
    that state. Chosen/rejected rows share target block, diffusion time, and
    stochastic mask positions.
    """
    if x0.shape[0] % 2:
        raise ValueError("block-conditional corruption requires pair halves")
    half = x0.shape[0] // 2
    block_size = int(model.block_size)
    seq_len = x0.shape[1]

    target_blocks = []
    for i in range(half):
        valid_positions = torch.nonzero(mask[i], as_tuple=False).flatten()
        valid_blocks = torch.unique(valid_positions // block_size)
        if not len(valid_blocks):
            raise ValueError("preference sequence has no scoreable RNA bases")
        pick = torch.randint(len(valid_blocks), (1,), device=x0.device)
        target_blocks.append(valid_blocks[pick].squeeze(0))
    pair_blocks = torch.stack(target_blocks)

    pair_t = model._sample_t(
        (half, block_size),
        x0.device,
        sampling_eps_min,
        sampling_eps_max,
        block_size=block_size)
    pair_scale, pair_p = model.noise(pair_t)

    xt = torch.full_like(x0, model.mask_index)
    target_mask = torch.zeros_like(mask)
    sigma_rows = []
    scale_rows = []
    for i in range(half):
        block_id = int(pair_blocks[i].item())
        start = block_id * block_size
        end = min(start + block_size, seq_len)
        width = end - start

        chosen = x0[i:i+1, start:end]
        rejected = x0[half+i:half+i+1, start:end]
        p = pair_p[i:i+1, :width]
        chosen_xt = model.q_xt(
            chosen,
            p,
            block_size=width,
            sampling_eps_min=sampling_eps_min,
            sampling_eps_max=sampling_eps_max)
        shared_mask = chosen_xt.eq(model.mask_index)
        rejected_xt = torch.where(
            shared_mask,
            torch.full_like(rejected, model.mask_index),
            rejected)

        # Finalized prefix, noisy current block, masked unseen suffix.
        xt[i, :start] = x0[i, :start]
        xt[half+i, :start] = x0[half+i, :start]
        xt[i, start:end] = chosen_xt[0]
        xt[half+i, start:end] = rejected_xt[0]
        target_mask[i, start:end] = mask[i, start:end]
        target_mask[half+i, start:end] = mask[half+i, start:end]

        sigma_i = model._sigma_from_p(pair_p[i:i+1, 0:1])
        scale_i = pair_scale[i:i+1, 0:1]
        sigma_rows.extend((sigma_i, sigma_i))
        scale_rows.extend((scale_i, scale_i))

    # Restore the batch layout expected by margin calculation.
    sigma = torch.cat(sigma_rows[0::2] + sigma_rows[1::2], dim=0)
    loss_scale = torch.cat(scale_rows[0::2] + scale_rows[1::2], dim=0)
    if model.ignore_bos:
        xt[:, 0] = x0[:, 0]
        target_mask[:, 0] = False
    x_input = torch.cat((xt, x0), dim=-1) if model.cross_attn else xt
    return Corruption(x0, x_input, sigma, loss_scale, target_mask)


def move(batch: Corruption, device) -> Corruption:
    return Corruption(*(x.to(device) for x in (batch.x0, batch.x_input, batch.sigma, batch.loss_scale, batch.mask)))


def score(model, batch: Corruption) -> torch.Tensor:
    logp = model(batch.x_input, sigma=batch.sigma).gather(-1, batch.x0[..., None]).squeeze(-1)
    mask = batch.mask.to(logp.dtype)
    mean_nelbo = (batch.loss_scale * logp * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    return -mean_nelbo


class Trainer:
    def __init__(self, args, policy, reference, tok, pairs, source, policy_device, reference_device):
        self.a, self.policy, self.reference, self.tok = args, policy.eval(), reference.eval(), tok
        self.pairs, self.source = list(pairs), source
        self.pdev, self.rdev = policy_device, reference_device
        self.trainable_params = [p for p in policy.parameters() if p.requires_grad]
        self.opt = AdamW(self.trainable_params, lr=args.learning_rate,
                         betas=(args.beta1, args.beta2), eps=args.adam_epsilon, weight_decay=args.weight_decay)
        checkpoint_lo = float(policy.sampling_eps_min) if hasattr(policy, "sampling_eps_min") else 1e-3
        checkpoint_hi = float(policy.sampling_eps_max) if hasattr(policy, "sampling_eps_max") else 1.0
        self.dpo_eps_min = checkpoint_lo if args.dpo_sampling_eps_min is None else args.dpo_sampling_eps_min
        self.dpo_eps_max = checkpoint_hi if args.dpo_sampling_eps_max is None else args.dpo_sampling_eps_max
        self.steps = 0
        self.out = Path(args.output_dir).expanduser() / f"run_{datetime.now():%Y%m%d_%H%M%S}"
        self.models, self.logs, self.seqs = self.out/"checkpoints", self.out/"logs", self.out/"sequences"
        for path in (self.models, self.logs, self.seqs): path.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(vars(args), (self.out/"config.yaml").open("w", encoding="utf-8"), sort_keys=True)
        self.history = self.logs/"training_history.csv"
        with self.history.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "epoch", "loss", "preference_accuracy", "policy_margin",
                "reference_margin", "implicit_reward_margin", "dpo_logit_mean",
                "dpo_logit_abs_mean", "dpo_logit_std", "grad_norm_mean",
                "grad_norm_max", "clip_fraction", "optimizer_steps"])
        with (self.seqs/"preference_pairs.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["pair_index", "chosen", "rejected", "chosen_length", "rejected_length", "length_delta", "chosen_gc", "rejected_gc"])
            for i, p in enumerate(self.pairs, 1): w.writerow([i, p.chosen, p.rejected, len(p.chosen), len(p.rejected), abs(len(p.chosen)-len(p.rejected)), gc(p.chosen), gc(p.rejected)])

    def log(self, text):
        print(text, flush=True)
        with (self.logs/"training.log").open("a", encoding="utf-8") as f: f.write(f"[{datetime.now():%F %T}] {text}\n")

    def batch_margins(self, seqs, pair_count):
        """Return policy/reference margins for K independent corruptions.

        ``seqs`` must be laid out as all chosen sequences followed by all
        rejected sequences. Each chosen/rejected pair shares diffusion time
        and mask positions. Policy/reference also evaluate the same x_t.
        """
        x0, mask = encode(seqs, self.tok, int(self.policy.config.model.length), self.pdev)
        policy_margins = []
        reference_margins = []
        for _ in range(self.a.num_noise_samples):
            if self.a.block_conditional:
                batch = corrupt_generation_block(
                    self.policy, x0, mask,
                    self.dpo_eps_min, self.dpo_eps_max)
            else:
                batch = corrupt(
                    self.policy,
                    x0,
                    mask,
                    paired=True,
                    sampling_eps_min=self.dpo_eps_min,
                    sampling_eps_max=self.dpo_eps_max)
            policy_score = score(self.policy, batch)
            policy_margins.append(
                policy_score[:pair_count] - policy_score[pair_count:]
            )
            with torch.no_grad():
                reference_score = score(
                    self.reference, move(batch, self.rdev)
                ).to(self.pdev)
                reference_margins.append(
                    reference_score[:pair_count] - reference_score[pair_count:]
                )
        return (torch.stack(policy_margins, dim=0),
                torch.stack(reference_margins, dim=0))

    def epoch(self, number):
        ids = list(range(len(self.pairs))); random.shuffle(ids)
        values = {x: [] for x in (
            "loss", "accuracy", "policy", "reference", "reward", "logit",
            "logit_abs", "logit_std", "grad_norm", "clipped")}
        starts = range(0, len(ids), self.a.batch_size)
        bar = tqdm(starts, total=math.ceil(len(ids)/self.a.batch_size), desc=f"DPO {number}/{self.a.epochs}")
        self.opt.zero_grad(set_to_none=True)
        for batch_no, start in enumerate(bar, 1):
            pairs = [self.pairs[i] for i in ids[start:start+self.a.batch_size]]; n = len(pairs)
            pm, rm = self.batch_margins(
                [p.chosen for p in pairs] + [p.rejected for p in pairs], n
            )
            logits = self.a.dpo_beta * (pm-rm)
            loss = ((1-self.a.label_smoothing)*-F.logsigmoid(logits) + self.a.label_smoothing*-F.logsigmoid(-logits)).mean()
            (loss/self.a.gradient_accumulation_steps).backward()
            update = batch_no % self.a.gradient_accumulation_steps == 0 or start+self.a.batch_size >= len(ids)
            if update:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.trainable_params,
                    self.a.max_grad_norm,
                    error_if_nonfinite=True)
                grad_norm_value = float(grad_norm.detach())
                values["grad_norm"].append(grad_norm_value)
                values["clipped"].append(float(grad_norm_value > self.a.max_grad_norm))
                self.opt.step(); self.opt.zero_grad(set_to_none=True); self.steps += 1
            batch_values = {
                "loss": loss,
                "accuracy": (logits > 0).float().mean(),
                "policy": pm.mean(),
                "reference": rm.mean(),
                "reward": (pm-rm).mean(),
                "logit": logits.mean(),
                "logit_abs": logits.abs().mean(),
                "logit_std": logits.std(unbiased=False),
            }
            for key, val in batch_values.items():
                values[key].append(float(val.detach()))
            bar.set_postfix(
                loss=f"{np.mean(values['loss']):.4f}",
                acc=f"{np.mean(values['accuracy']):.3f}",
                z=f"{np.mean(values['logit_abs']):.4g}",
                grad=f"{np.mean(values['grad_norm']):.3g}" if values["grad_norm"] else "-")
        result = {k: float(np.mean(v)) for k, v in values.items()}
        result["grad_norm_max"] = float(np.max(values["grad_norm"]))
        return result

    def save(self, name, epoch):
        try: ckpt = torch.load(self.source, map_location="cpu", weights_only=False)
        except TypeError: ckpt = torch.load(self.source, map_location="cpu")
        ckpt["state_dict"] = {k: v.detach().cpu() for k, v in self.policy.state_dict().items()}
        ckpt["ema"] = {"decay": self.a.output_ema_decay, "num_updates": None,
                       "shadow_params": [p.detach().cpu().clone() for p in self.policy._get_parameters()]}
        ckpt.pop("optimizer_states", None); ckpt.pop("lr_schedulers", None)
        ckpt["dpo_metadata"] = {"training_method": "offline_diffusion_dpo", "source_checkpoint": str(self.source),
                                "epoch": epoch, "global_update": self.steps, "positive_data": self.a.positive_data,
                                "negative_data": self.a.negative_data, "dpo_beta": self.a.dpo_beta,
                                "num_noise_samples": self.a.num_noise_samples,
                                "dpo_sampling_eps_min": self.dpo_eps_min,
                                "dpo_sampling_eps_max": self.dpo_eps_max,
                                "paired_corruption_mask": True,
                                "block_conditional": self.a.block_conditional,
                                "noise_loss_reduction": "mean_of_per_corruption_dpo_losses",
                                "likelihood_surrogate": "negative_mean_diffusion_denoising_nelbo"}
        path = self.models/f"{name}.ckpt"; torch.save(ckpt, path); self.log(f"saved: {path}")

    def train(self):
        self.log(
            f"starting offline diffusion DPO: pairs={len(self.pairs)}, "
            f"epochs={self.a.epochs}, beta={self.a.dpo_beta}, "
            f"noise_samples={self.a.num_noise_samples}, "
            f"dpo_eps=[{self.dpo_eps_min}, {self.dpo_eps_max}], "
            f"paired_mask=True, block_conditional={self.a.block_conditional}")
        for epoch in range(1, self.a.epochs+1):
            before = self.steps; m = self.epoch(epoch)
            with self.history.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    epoch, m["loss"], m["accuracy"], m["policy"],
                    m["reference"], m["reward"], m["logit"],
                    m["logit_abs"], m["logit_std"], m["grad_norm"],
                    m["grad_norm_max"], m["clipped"], self.steps-before])
            self.log(
                f"epoch={epoch} loss={m['loss']:.6f} "
                f"pref_acc={m['accuracy']:.3f} "
                f"implicit_reward_margin={m['reward']:.6f} "
                f"dpo_logit_abs={m['logit_abs']:.6g} "
                f"grad_norm={m['grad_norm']:.6g} "
                f"grad_norm_max={m['grad_norm_max']:.6g} "
                f"clip_fraction={m['clipped']:.3f}")
            if epoch % self.a.save_interval == 0 and epoch < self.a.epochs: self.save(f"dpo_epoch_{epoch}", epoch)
        self.save("dpo_final", self.a.epochs); self.log(f"complete: {self.out}")


def arguments():
    p = argparse.ArgumentParser(description="Offline DPO-style tuning for SoftMol BD3LM")
    p.add_argument("--positive_data", required=True); p.add_argument("--negative_data", required=True)
    p.add_argument("--sequence_column"); p.add_argument("--pairing_strategy", choices=("length_gc", "shuffle", "index"), default="length_gc")
    p.add_argument("--min_sequence_length", type=int, default=2); p.add_argument("--max_sequence_length", type=int, default=200)
    p.add_argument("--checkpoint", default=DEFAULT_CKPT); p.add_argument("--vocab_path", default=DEFAULT_VOCAB); p.add_argument("--model", default="rna-small-89M")
    g = p.add_mutually_exclusive_group(); g.add_argument("--init_from_ema", dest="init_from_ema", action="store_true"); g.add_argument("--no_init_from_ema", dest="init_from_ema", action="store_false"); p.set_defaults(init_from_ema=True)
    p.add_argument("--learning_rate", type=float, default=3e-6); p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--beta1", type=float, default=.9); p.add_argument("--beta2", type=float, default=.999); p.add_argument("--adam_epsilon", type=float, default=1e-8)
    p.add_argument("--dpo_beta", type=float, default=.05); p.add_argument("--label_smoothing", type=float, default=.05)
    p.add_argument("--batch_size", type=int, default=2); p.add_argument("--gradient_accumulation_steps", type=int, default=1); p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--num_noise_samples", type=int, default=1,
                   help="Independent per-corruption DPO losses averaged per preference pair")
    p.add_argument("--dpo_sampling_eps_min", type=float,
                   help="Minimum diffusion time for DPO only; overrides checkpoint value")
    p.add_argument("--dpo_sampling_eps_max", type=float,
                   help="Maximum diffusion time for DPO only; overrides checkpoint value")
    p.add_argument("--block_conditional", action="store_true",
                   help="Score one sampled generation block with a clean prefix")
    p.add_argument("--max_grad_norm", type=float, default=1.0); p.add_argument("--freeze_n_blocks", type=int, default=0); p.add_argument("--freeze_embedding", action="store_true")
    p.add_argument("--device", default="auto"); p.add_argument("--reference_device", default="same")
    p.add_argument("--output_dir", default=DEFAULT_OUT); p.add_argument("--output_ema_decay", type=float, default=.9999); p.add_argument("--save_interval", type=int, default=1); p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def validate(a):
    if a.min_sequence_length < 1 or a.max_sequence_length < a.min_sequence_length: raise ValueError("invalid sequence length limits")
    if min(a.batch_size, a.gradient_accumulation_steps, a.epochs, a.save_interval, a.num_noise_samples) < 1: raise ValueError("batch/accumulation/epoch/save/noise-sample values must be positive")
    if a.dpo_beta <= 0 or not 0 <= a.label_smoothing < .5: raise ValueError("invalid DPO beta or label smoothing")
    if not 0 <= a.output_ema_decay <= 1 or a.freeze_n_blocks < 0: raise ValueError("invalid EMA decay or freeze count")
    if (a.dpo_sampling_eps_min is None) != (a.dpo_sampling_eps_max is None):
        raise ValueError("set both --dpo_sampling_eps_min and --dpo_sampling_eps_max, or neither")
    if a.dpo_sampling_eps_min is not None and not 0 < a.dpo_sampling_eps_min <= a.dpo_sampling_eps_max <= 1:
        raise ValueError("DPO sampling eps must satisfy 0 < min <= max <= 1")


def main():
    a = arguments(); validate(a)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    source = resolve_checkpoint(a.checkpoint); cfg = build_config(a); tok = dataloader.get_tokenizer(cfg)
    capacity = int(cfg.model.length)-2
    if a.max_sequence_length > capacity: raise ValueError(f"max length {a.max_sequence_length} exceeds model capacity {capacity}")
    pos, neg = load_sequences(a.positive_data, a.sequence_column), load_sequences(a.negative_data, a.sequence_column)
    keep = lambda s: a.min_sequence_length <= len(s) <= a.max_sequence_length
    pairs = make_pairs([s for s in pos if keep(s)], [s for s in neg if keep(s)], a.pairing_strategy, a.seed)
    if not pairs: raise ValueError("no preference pairs remain after filtering")
    pdev = device_from(a.device); rdev = device_from(a.reference_device, pdev)
    print(f"loading policy/reference from {source}", flush=True)
    policy = load_model(source, tok, cfg, pdev, a.init_from_ema); trainable, total = freeze(policy, a.freeze_n_blocks, a.freeze_embedding)
    reference = load_model(source, tok, cfg, rdev, a.init_from_ema).requires_grad_(False)
    print(f"pairs={len(pairs)} devices={pdev}/{rdev} trainable={trainable}/{total}", flush=True)
    Trainer(a, policy, reference, tok, pairs, source, pdev, rdev).train()


if __name__ == "__main__": main()

# Example:
# CUDA_VISIBLE_DEVICES=0,1 python dpo_block_offline_finetune.py \
#   --positive_data positive.txt --negative_data negative.txt \
#   --checkpoint checkpoints/best.ckpt \
#   --device cuda:0 --reference_device cuda:1 --num_noise_samples 4 \
#   --dpo_sampling_eps_min 0.30 --dpo_sampling_eps_max 0.80 --epochs 1
