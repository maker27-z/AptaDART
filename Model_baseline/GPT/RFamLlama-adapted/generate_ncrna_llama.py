import argparse
import time

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rfam_ncrna_data import BOS_ID, EOS_ID, ID_TO_RNA


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = LlamaConfig.from_dict(checkpoint['llama_config'])
    config.use_cache = False
    model = LlamaForCausalLM(config)
    model.load_state_dict(checkpoint['model'])
    return model.cuda().eval()


@torch.inference_mode()
def generate_batch(model, count, generator, min_length, max_length, temperature):
    input_ids = torch.full(
        (count, 1), BOS_ID, dtype=torch.long, device='cuda')
    finished = torch.zeros(count, dtype=torch.bool, device='cuda')
    lengths = torch.zeros(count, dtype=torch.long, device='cuda')

    for _ in range(max_length):
        with torch.cuda.amp.autocast(dtype=torch.float16):
            logits = model(input_ids=input_ids).logits[:, -1, :].float()
        logits /= temperature
        masked = torch.full_like(logits, -torch.inf)
        masked[:, 4:8] = logits[:, 4:8]
        eos_allowed = lengths >= min_length
        masked[eos_allowed, EOS_ID] = logits[eos_allowed, EOS_ID]
        masked[finished] = -torch.inf
        masked[finished, EOS_ID] = 0.0
        sampled = torch.multinomial(
            torch.softmax(masked, dim=-1), 1,
            generator=generator).squeeze(1)
        active = ~finished
        emitted_base = active & sampled.ne(EOS_ID)
        lengths[emitted_base] += 1
        finished |= active & sampled.eq(EOS_ID)
        finished |= lengths.ge(max_length)
        input_ids = torch.cat([input_ids, sampled[:, None]], dim=1)
        if bool(finished.all()):
            break

    rows = input_ids.cpu().tolist()
    sequences = []
    for row in rows:
        bases = []
        for token in row[1:]:
            if token == EOS_ID:
                break
            if token in ID_TO_RNA:
                bases.append(ID_TO_RNA[token])
        sequences.append(''.join(bases)[:max_length])
    if not all(min_length <= len(sequence) <= max_length for sequence in sequences):
        raise RuntimeError('invalid generated length')
    return sequences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--min_length', type=int, default=16)
    parser.add_argument('--max_length', type=int, default=200)
    parser.add_argument('--temperature', type=float, default=1.0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    model = load_model(args.checkpoint)
    generated = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    for offset in range(0, args.num_samples, args.batch_size):
        current = min(args.batch_size, args.num_samples - offset)
        generated.extend(generate_batch(
            model, current, generator, args.min_length,
            args.max_length, args.temperature))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    with open(args.output, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(generated) + '\n')
    print(
        f'generated={len(generated)} elapsed_seconds={elapsed:.6f} '
        f'sequences_per_second={len(generated) / elapsed:.3f} '
        f'min_length={min(map(len, generated))} '
        f'max_length={max(map(len, generated))} '
        f'unique_sequences={len(set(generated))}', flush=True)


if __name__ == '__main__':
    main()
