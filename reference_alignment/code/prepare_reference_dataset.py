#!/usr/bin/env python3
"""Build a deterministic, length-stratified 9:1 HF split from a reference FASTA."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from datasets import Dataset, DatasetDict


def read_fasta(path: Path):
    records, name, chunks = [], None, []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(chunks)))
            name, chunks = line[1:].strip() or f"record_{len(records)}", []
        else:
            if name is None:
                raise ValueError("Sequence encountered before the first FASTA header")
            chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def normalize(seq: str) -> str:
    seq = "".join(seq.split()).upper().replace("T", "U")
    invalid = sorted(set(seq) - set("ACGUN"))
    if invalid or not seq:
        raise ValueError(f"Invalid sequence symbols: {invalid}")
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--validation-fraction", type=float, default=0.1)
    args = ap.parse_args()

    rows = []
    for i, (name, raw_seq) in enumerate(read_fasta(args.fasta)):
        seq = normalize(raw_seq)
        rows.append({"id": name or f"record_{i}", "input": seq, "length": len(seq)})

    # Keep exact duplicates in the same split, while stratifying unique-sequence
    # groups by 10-nt length bins. All original FASTA records are retained.
    groups = defaultdict(list)
    for row in rows:
        groups[row["input"]].append(row)
    strata = defaultdict(list)
    for seq, members in groups.items():
        strata[min(len(seq) // 10, 20)].append((seq, members))

    rng = random.Random(args.seed)
    train, validation = [], []
    for key in sorted(strata):
        seq_groups = strata[key]
        rng.shuffle(seq_groups)
        target = max(1, round(sum(len(m) for _, m in seq_groups) * args.validation_fraction))
        held = 0
        for _, members in seq_groups:
            destination = validation if held < target else train
            destination.extend(members)
            if destination is validation:
                held += len(members)

    rng.shuffle(train)
    rng.shuffle(validation)
    args.output.mkdir(parents=True, exist_ok=True)
    DatasetDict(
        {
            "train": Dataset.from_list(train),
            "validation": Dataset.from_list(validation),
        }
    ).save_to_disk(str(args.output / "hf_dataset"))

    with (args.output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "id", "length", "sha256", "input"])
        writer.writeheader()
        for split, split_rows in (("train", train), ("validation", validation)):
            for row in split_rows:
                writer.writerow(
                    {
                        "split": split,
                        "id": row["id"],
                        "length": row["length"],
                        "sha256": hashlib.sha256(row["input"].encode()).hexdigest(),
                        "input": row["input"],
                    }
                )
    summary = {
        "source": str(args.fasta.resolve()),
        "seed": args.seed,
        "requested_ratio": [0.9, 0.1],
        "total": len(rows),
        "train": len(train),
        "validation": len(validation),
        "actual_validation_fraction": len(validation) / len(rows),
        "unique_sequences": len(groups),
        "exact_overlap_between_splits": len(
            {r["input"] for r in train} & {r["input"] for r in validation}
        ),
    }
    (args.output / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
