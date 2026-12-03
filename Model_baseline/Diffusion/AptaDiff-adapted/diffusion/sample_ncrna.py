import argparse
import time

import torch

from model import get_model
from ncrna_data import decode_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--length', type=int, required=True)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    config = argparse.Namespace(**checkpoint['config'])
    model = get_model(config, data_shape=(config.max_len,), num_classes=4)
    model.load_state_dict(checkpoint['model'])
    model.cuda().eval()

    generated = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    for offset in range(0, args.num_samples, args.batch_size):
        current = min(args.batch_size, args.num_samples - offset)
        tokens = model.sample_length(current, args.length, args.seed + offset)
        generated.extend(decode_batch(tokens.cpu()))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    with open(args.output, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(generated) + '\n')
    print(f'generated={len(generated)} elapsed_seconds={elapsed:.6f} '
          f'sequences_per_second={len(generated) / elapsed:.3f}')


if __name__ == '__main__':
    main()
