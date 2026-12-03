import argparse
from collections import defaultdict
import time

import numpy as np
import torch

from model import get_model
from ncrna_data import decode_batch


def main():
    parser = argparse.ArgumentParser(
        description='Sample ncRNA lengths from the training-set empirical distribution')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--length_index', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    config = argparse.Namespace(**checkpoint['config'])
    model = get_model(config, data_shape=(config.max_len,), num_classes=4)
    model.load_state_dict(checkpoint['model'])
    model.cuda().eval()

    observed_lengths = np.load(args.length_index)['lengths'].astype(np.int64)
    rng = np.random.default_rng(args.seed)
    requested_lengths = rng.choice(
        observed_lengths, size=args.num_samples, replace=True)
    positions_by_length = defaultdict(list)
    for position, length in enumerate(requested_lengths):
        positions_by_length[int(length)].append(position)

    generated = [None] * args.num_samples
    torch.cuda.synchronize()
    started = time.perf_counter()
    for length in sorted(positions_by_length):
        positions = positions_by_length[length]
        for offset in range(0, len(positions), args.batch_size):
            current_positions = positions[offset:offset + args.batch_size]
            tokens = model.sample_length(
                len(current_positions), length,
                seed=args.seed * 1_000_003 + length * 10_007 + offset)
            sequences = decode_batch(tokens.cpu())
            for position, sequence in zip(current_positions, sequences):
                generated[position] = sequence
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    with open(args.output, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(generated) + '\n')
    unique, counts = np.unique(requested_lengths, return_counts=True)
    print(
        f'generated={len(generated)} elapsed_seconds={elapsed:.6f} '
        f'sequences_per_second={len(generated) / elapsed:.3f} '
        f'min_length={int(unique.min())} max_length={int(unique.max())} '
        f'unique_lengths={len(unique)}')


if __name__ == '__main__':
    main()
