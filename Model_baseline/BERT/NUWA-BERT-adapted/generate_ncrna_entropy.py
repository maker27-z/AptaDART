import argparse
import time

import numpy as np
import torch
from transformers import BertConfig, BertForMaskedLM

from nuwa_ncrna_data import CLS_ID, ID_TO_RNA, MASK_ID, SEP_ID


@torch.inference_mode()
def generate_batch(model, lengths, generator, temperature=1.0):
    device = next(model.parameters()).device
    lengths = [int(length) for length in lengths]
    count = len(lengths)
    max_length = max(lengths)
    input_ids = torch.zeros(
        (count, max_length + 2), dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    for row, length in enumerate(lengths):
        input_ids[row, 0] = CLS_ID
        input_ids[row, 1:length + 1] = MASK_ID
        input_ids[row, length + 1] = SEP_ID
        attention_mask[row, :length + 2] = 1
    token_type_ids = torch.zeros_like(input_ids)

    for _ in range(max_length):
        with torch.cuda.amp.autocast():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).logits[:, :, 5:9]
        probabilities = torch.softmax(logits.float() / temperature, dim=-1)
        entropy = -(probabilities * torch.log(probabilities + 1e-8)).sum(dim=-1)
        remaining = input_ids.eq(MASK_ID)
        active_rows = remaining.any(dim=1).nonzero(as_tuple=True)[0]
        if active_rows.numel() == 0:
            break
        entropy.masked_fill_(~remaining, -1.0)
        positions = entropy.argmax(dim=1)
        selected = probabilities[active_rows, positions[active_rows]]
        sampled = torch.multinomial(selected, 1, generator=generator).squeeze(1) + 5
        input_ids[active_rows, positions[active_rows]] = sampled
    return [
        ''.join(ID_TO_RNA[int(token)] for token in row[1:length + 1])
        for row, length in zip(input_ids.cpu(), lengths)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--length_index', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--temperature', type=float, default=1.0)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model = BertForMaskedLM(BertConfig.from_dict(checkpoint['bert_config']))
    model.load_state_dict(checkpoint['model'])
    model.cuda().eval()
    generator = torch.Generator(device='cuda').manual_seed(args.seed)

    observed_lengths = np.load(args.length_index)['lengths'].astype(np.int64)
    rng = np.random.default_rng(args.seed)
    requested_lengths = rng.choice(observed_lengths, args.num_samples, replace=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    generated = []
    for offset in range(0, args.num_samples, args.batch_size):
        batch_lengths = requested_lengths[offset:offset + args.batch_size]
        generated.extend(generate_batch(
            model, batch_lengths, generator, args.temperature))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    with open(args.output, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(generated) + '\n')
    unique = np.unique(requested_lengths)
    print(
        f'generated={len(generated)} elapsed_seconds={elapsed:.6f} '
        f'sequences_per_second={len(generated) / elapsed:.3f} '
        f'min_length={int(unique.min())} max_length={int(unique.max())} '
        f'unique_lengths={len(unique)}')


if __name__ == '__main__':
    main()
