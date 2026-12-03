import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import load_from_disk
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from model import get_model
from ncrna_data import (
    DistributedLengthBucketBatchSampler,
    RNASequenceDataset,
    build_index,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Unconditional AptaDiff multinomial diffusion for ncRNA')
    parser.add_argument('--dataset_path', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_len', type=int, default=200)
    parser.add_argument('--save_every_steps', type=int, default=10000)
    parser.add_argument('--max_steps', type=int, default=0,
                        help='0 trains all requested epochs; positive values are useful for smoke tests')
    parser.add_argument('--limit_train_rows', type=int, default=0)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--resume', default=None)
    parser.add_argument('--transformer_dim', type=int, default=512)
    parser.add_argument('--transformer_heads', type=int, default=16)
    parser.add_argument('--transformer_depth', type=int, default=12)
    parser.add_argument('--transformer_blocks', type=int, default=1)
    parser.add_argument('--transformer_dropout', type=float, default=0.0)
    parser.add_argument('--transformer_reversible', action='store_true')
    parser.add_argument('--transformer_local_heads', type=int, default=0)
    parser.add_argument('--transformer_local_size', type=int, default=1)
    parser.add_argument('--diffusion_steps', type=int, default=1000)
    parser.add_argument('--diffusion_loss', default='vb_stochastic')
    parser.add_argument('--diffusion_parametrization', default='x0')
    parser.add_argument('--diffusion_condition_type', default='none', choices=['none'])
    parser.add_argument('--input_dp_rate', type=float, default=0.0)
    parser.add_argument('--enc_embed_size', type=int, default=0)
    parser.add_argument('--local_rank', type=int, default=0,
                        help=argparse.SUPPRESS)
    return parser.parse_args()


def setup_distributed(cli_local_rank=0):
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', str(cli_local_rank)))
    if world_size > 1:
        dist.init_process_group(backend='nccl')
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def save_checkpoint(path, model, optimizer, scaler, epoch, step, args):
    module = model.module if isinstance(model, DistributedDataParallel) else model
    torch.save({
        'model': module.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict(),
        'epoch': epoch,
        'global_step': step,
        'config': vars(args),
        'alphabet': ['A', 'U', 'G', 'C'],
        'architecture': 'AptaDiff unconditional multinomial diffusion',
    }, path)


def main():
    args = parse_args()
    rank, local_rank, world_size = setup_distributed(args.local_rank)
    torch.manual_seed(args.seed + rank)
    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'config.json').write_text(
            json.dumps(vars(args), indent=2), encoding='utf-8')

    datasets = load_from_disk(args.dataset_path)
    train_hf = datasets['train']
    if args.limit_train_rows > 0:
        train_hf = train_hf.select(range(min(args.limit_train_rows, len(train_hf))))
    index_path = output_dir / 'train_valid_index.npz'
    if rank == 0:
        build_index(train_hf, index_path, max_len=args.max_len)
    if world_size > 1:
        dist.barrier()
    indices, lengths = build_index(train_hf, index_path, max_len=args.max_len)
    train_dataset = RNASequenceDataset(train_hf, indices)
    sampler = DistributedLengthBucketBatchSampler(
        lengths, args.batch_size, rank, world_size, True, args.seed)
    loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = get_model(args, data_shape=(args.max_len,), num_classes=4).cuda(local_rank)
    if world_size > 1:
        model = DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    start_epoch = 0
    global_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        target = model.module if isinstance(model, DistributedDataParallel) else model
        target.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scaler' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler'])
        start_epoch = checkpoint['epoch'] + 1
        global_step = checkpoint['global_step']

    model.train()
    stop_training = False
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        for tokens in loader:
            tokens = tokens.cuda(local_rank, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                log_prob = model(tokens, None)
                loss = -log_prob.sum() / (math.log(2) * tokens.numel())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            if rank == 0 and global_step % 100 == 0:
                print(f'epoch={epoch} step={global_step} bits_per_nt={loss.item():.5f}', flush=True)
            if rank == 0 and global_step % args.save_every_steps == 0:
                save_checkpoint(output_dir / 'checkpoint.pt', model, optimizer, scaler,
                                epoch, global_step, args)
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_training = True
                break
        if rank == 0:
            save_checkpoint(output_dir / 'checkpoint.pt', model, optimizer, scaler,
                            epoch, global_step, args)
        if stop_training:
            break
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
