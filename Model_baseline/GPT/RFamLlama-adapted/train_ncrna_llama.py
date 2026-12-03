import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import load_from_disk
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM, get_linear_schedule_with_warmup

from rfam_ncrna_data import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    DistributedLengthBucketBatchSampler,
    RNASequenceDataset,
    build_index,
    collate_same_length,
)


def parse_args():
    parser = argparse.ArgumentParser(description='RFamLlama-large ncRNA pretraining')
    parser.add_argument('--dataset_path', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_len', type=int, default=200)
    parser.add_argument('--save_every_steps', type=int, default=500)
    parser.add_argument('--log_every_steps', type=int, default=50)
    parser.add_argument('--resume', default=None)
    parser.add_argument('--max_steps', type=int, default=0)
    parser.add_argument('--limit_train_rows', type=int, default=0)
    parser.add_argument('--gradient_checkpointing', action='store_true')
    parser.add_argument('--local_rank', type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def setup_distributed(cli_local_rank):
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', str(cli_local_rank)))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group('nccl')
    return rank, local_rank, world_size


def build_model():
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=10,
        num_attention_heads=32,
        num_key_value_heads=16,
        max_position_embeddings=512,
        hidden_act='silu',
        rms_norm_eps=1e-6,
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
        tie_word_embeddings=False,
        use_cache=False,
    )
    return LlamaForCausalLM(config)


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, step,
                    args, resume_epoch, resume_batch):
    module = model.module if isinstance(model, DistributedDataParallel) else model
    temporary = path.with_suffix('.tmp')
    torch.save({
        'model': module.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(),
        'epoch': epoch,
        'global_step': step,
        'resume_epoch': resume_epoch,
        'resume_batch': resume_batch,
        'config': vars(args),
        'llama_config': module.config.to_dict(),
        'vocab': ['[PAD]', '[UNK]', '[BOS]', '[EOS]', 'A', 'U', 'G', 'C'],
        'architecture': 'RFamLlama-large GPT-style causal decoder, unconditional ncRNA adaptation',
    }, temporary)
    os.replace(temporary, path)


def main():
    args = parse_args()
    rank, local_rank, world_size = setup_distributed(args.local_rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'config.json').write_text(
            json.dumps(vars(args), indent=2), encoding='utf-8')

    dataset_dict = load_from_disk(args.dataset_path)
    train_hf = dataset_dict['train']
    if args.limit_train_rows:
        train_hf = train_hf.select(range(min(args.limit_train_rows, len(train_hf))))
    index_path = output_dir / 'train_valid_index.npz'
    if rank == 0:
        build_index(train_hf, index_path, max_len=args.max_len)
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
    indices, lengths = build_index(train_hf, index_path, max_len=args.max_len)
    dataset = RNASequenceDataset(train_hf, indices)
    sampler = DistributedLengthBucketBatchSampler(
        lengths, args.batch_size, rank, world_size, True, args.seed)
    loader = DataLoader(
        dataset, batch_sampler=sampler, collate_fn=collate_same_length,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0)

    model = build_model()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.cuda(local_rank)
    if world_size > 1:
        model = DistributedDataParallel(
            model, device_ids=[local_rank], gradient_as_bucket_view=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate,
        betas=(0.9, 0.999), weight_decay=args.weight_decay)
    total_steps = len(sampler) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=max(total_steps, 1))
    scaler = torch.cuda.amp.GradScaler()

    start_epoch = 0
    resume_batch = 0
    global_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        target = model.module if isinstance(model, DistributedDataParallel) else model
        target.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch = checkpoint.get('resume_epoch', checkpoint['epoch'] + 1)
        resume_batch = checkpoint.get('resume_batch', 0)
        global_step = checkpoint['global_step']
        del checkpoint

    model.train()
    stop_training = False
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        for batch_in_epoch, (input_ids, attention_mask, labels) in enumerate(loader):
            if epoch == start_epoch and batch_in_epoch < resume_batch:
                continue
            input_ids = input_ids.cuda(local_rank, non_blocking=True)
            attention_mask = attention_mask.cuda(local_rank, non_blocking=True)
            labels = labels.cuda(local_rank, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                ).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1

            if rank == 0 and global_step % args.log_every_steps == 0:
                print(
                    f'epoch={epoch} step={global_step}/{total_steps} '
                    f'batch={batch_in_epoch + 1}/{len(sampler)} '
                    f'loss={loss.item():.6f} lr={scheduler.get_last_lr()[0]:.8g}',
                    flush=True)
            if rank == 0 and global_step % args.save_every_steps == 0:
                save_checkpoint(
                    output_dir / 'checkpoint.pt', model, optimizer, scheduler,
                    scaler, epoch, global_step, args, epoch, batch_in_epoch + 1)
            if args.max_steps and global_step >= args.max_steps:
                stop_training = True
                break
        if rank == 0:
            save_checkpoint(
                output_dir / 'checkpoint.pt', model, optimizer, scheduler,
                scaler, epoch, global_step, args, epoch + 1, 0)
        resume_batch = 0
        if stop_training:
            break

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
