#!/usr/bin/env python3
"""Export a SoftMol checkpoint's EMA weights as the policy state_dict."""

from __future__ import annotations

import argparse
import sys
from argparse import Namespace
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import dataloader
import diffusion
import sample
from models.ema import ExponentialMovingAverage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="rna-small-89M")
    ap.add_argument("--ema-decay", type=float, default=0.99)
    args = ap.parse_args()

    ns = Namespace(
        model=args.model, seed=42, block_size=8, steps=128, length=208,
        eval_bsz=1, nucleus=0.95, ckpt=str(args.checkpoint),
        vocab=str(args.vocab), prefix=None, next_block_only=False,
        temperature=1.0, first_hitting=True, top1=True,
        num_samples=1, disable_ema=False,
    )
    config = sample._build_config(ns, args.output.parent / "unused_samples")
    tokenizer = dataloader.get_tokenizer(config)
    model = diffusion.Diffusion.load_from_checkpoint(
        str(args.checkpoint), tokenizer=tokenizer, config=config,
        strict=False, weights_only=False, map_location="cpu"
    )
    if model.ema is None:
        raise ValueError("Checkpoint does not contain an active EMA")
    model.ema.copy_to(model._get_parameters())

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint["state_dict"] = model.state_dict()
    fresh_ema = ExponentialMovingAverage(model._get_parameters(), decay=args.ema_decay)
    checkpoint["ema"] = fresh_ema.state_dict()
    checkpoint["sampling_eps_min"] = torch.tensor(1e-3)
    checkpoint["sampling_eps_max"] = torch.tensor(1.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(f"exported_ema_policy={args.output}")


if __name__ == "__main__":
    main()
