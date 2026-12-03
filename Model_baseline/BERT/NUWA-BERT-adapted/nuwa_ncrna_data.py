from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3
MASK_ID = 4
RNA_TO_ID = {'A': 5, 'U': 6, 'G': 7, 'C': 8, 'N': UNK_ID}
ID_TO_RNA = {5: 'A', 6: 'U', 7: 'G', 8: 'C'}
VOCAB_SIZE = 9


def build_index(dataset, cache_path, min_len=1, max_len=200):
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = np.load(cache_path)
        return cached['indices'], cached['lengths']
    valid_indices = []
    lengths = []
    row_id = 0
    for batch in dataset.iter(batch_size=10000):
        for sequence in batch['input']:
            sequence = sequence.upper().replace('T', 'U')
            if min_len <= len(sequence) <= max_len and set(sequence) <= RNA_TO_ID.keys():
                valid_indices.append(row_id)
                lengths.append(len(sequence))
            row_id += 1
    indices = np.asarray(valid_indices, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int16)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, indices=indices, lengths=lengths)
    return indices, lengths


class RNASequenceDataset(Dataset):
    def __init__(self, hf_dataset, indices):
        self.dataset = hf_dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        sequence = self.dataset[int(self.indices[item])]['input'].upper().replace('T', 'U')
        ids = [CLS_ID] + [RNA_TO_ID[base] for base in sequence] + [SEP_ID]
        return torch.tensor(ids, dtype=torch.long)


class DistributedLengthBucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, rank=0, world_size=1, shuffle=True, seed=0):
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        buckets = defaultdict(list)
        for dataset_index, length in enumerate(lengths):
            buckets[int(length)].append(dataset_index)
        self.buckets = dict(buckets)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _all_batch_groups(self):
        rng = random.Random(self.seed + self.epoch)
        groups = []
        for indices in self.buckets.values():
            current = indices.copy()
            if self.shuffle:
                rng.shuffle(current)
            global_batch_size = self.batch_size * self.world_size
            for offset in range(0, len(current), global_batch_size):
                global_batch = current[offset:offset + global_batch_size]
                if len(global_batch) < self.world_size:
                    # Only very small terminal groups need duplicates; no real
                    # sample is discarded and every DDP rank still participates.
                    needed = self.world_size - len(global_batch)
                    global_batch.extend(
                        current[i % len(current)] for i in range(needed))
                groups.append([
                    global_batch[rank::self.world_size]
                    for rank in range(self.world_size)
                ])
        if self.shuffle:
            rng.shuffle(groups)
        return groups

    def __iter__(self):
        for group in self._all_batch_groups():
            yield group[self.rank]

    def __len__(self):
        global_batch_size = self.batch_size * self.world_size
        return sum((len(indices) + global_batch_size - 1) // global_batch_size
                   for indices in self.buckets.values())


def collate_same_length(batch):
    input_ids = torch.stack(batch)
    attention_mask = torch.ones_like(input_ids)
    token_type_ids = torch.zeros_like(input_ids)
    return input_ids, attention_mask, token_type_ids


def apply_dynamic_mlm(input_ids, attention_mask, probability):
    labels = input_ids.clone()
    candidates = attention_mask.bool()
    candidates &= input_ids.ne(CLS_ID)
    candidates &= input_ids.ne(SEP_ID)
    candidates &= input_ids.ne(PAD_ID)
    masked = torch.rand(input_ids.shape, device=input_ids.device) < probability
    masked &= candidates
    missing = masked.sum(dim=1).eq(0)
    if missing.any():
        for row in missing.nonzero(as_tuple=True)[0]:
            positions = candidates[row].nonzero(as_tuple=True)[0]
            chosen = positions[torch.randint(len(positions), (1,), device=input_ids.device)]
            masked[row, chosen] = True
    labels[~masked] = -100
    corrupted = input_ids.clone()
    replacement_draw = torch.rand(input_ids.shape, device=input_ids.device)
    corrupted[masked & (replacement_draw < 0.8)] = MASK_ID
    random_positions = masked & (replacement_draw >= 0.8) & (replacement_draw < 0.9)
    random_tokens = torch.randint(5, 9, input_ids.shape, device=input_ids.device)
    corrupted[random_positions] = random_tokens[random_positions]
    return corrupted, labels
