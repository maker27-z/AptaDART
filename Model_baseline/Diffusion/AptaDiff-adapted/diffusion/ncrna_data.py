from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


RNA_TO_ID = {'A': 0, 'U': 1, 'G': 2, 'C': 3}
ID_TO_RNA = {value: key for key, value in RNA_TO_ID.items()}


def build_index(dataset, cache_path, min_len=1, max_len=200):
    """Cache valid row ids and lengths without rewriting the HF dataset."""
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
        return torch.tensor([RNA_TO_ID[base] for base in sequence], dtype=torch.long)


class DistributedLengthBucketBatchSampler(Sampler):
    """Same-length batches, sharded evenly across DDP ranks."""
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

    def _all_batches(self):
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for indices in self.buckets.values():
            current = indices.copy()
            if self.shuffle:
                rng.shuffle(current)
            usable = len(current) - (len(current) % self.batch_size)
            batches.extend(current[i:i + self.batch_size]
                           for i in range(0, usable, self.batch_size))
        if self.shuffle:
            rng.shuffle(batches)
        usable = len(batches) - (len(batches) % self.world_size)
        return batches[:usable]

    def __iter__(self):
        batches = self._all_batches()
        yield from batches[self.rank::self.world_size]

    def __len__(self):
        total = sum(len(indices) // self.batch_size for indices in self.buckets.values())
        return (total // self.world_size)


def decode_batch(tokens):
    return [''.join(ID_TO_RNA[int(token)] for token in row) for row in tokens]
