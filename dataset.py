import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import utils
LOGGER = utils.get_logger(__name__)

# class RNADataset(Dataset):
#     def __init__(self, raw_datasets, data_type, tokenizer, max_length: int = None):
#         self.data = raw_datasets[data_type]
#         self.tokenizer = tokenizer
#         self.max_length = int(max_length) if max_length is not None else None
#         self._valid_nt = {"A", "U", "G", "C", "N"}
#         if self.max_length is not None and self.max_length < 2:
#             raise ValueError("max_length must be >= 2 so [BOS]/[EOS] can be retained.")

#         assert hasattr(tokenizer, 'bos_token_id')
#         assert hasattr(tokenizer, 'eos_token_id')
#         assert hasattr(tokenizer, 'pad_token_id')
#         assert tokenizer.bos_token_id is not None
#         assert tokenizer.eos_token_id is not None
#         assert tokenizer.pad_token_id is not None

#         LOGGER.info(f"RNADataset initialized with {len(self.data)} samples")
#         LOGGER.info(f"Max length: {self.max_length}")

#     def __len__(self):
#         return len(self.data)

#     def _extract_sequence(self, sample):
#         for key in ("input", "sequence", "seq", "text", "rna"):
#             if key in sample and sample[key] is not None:
#                 return str(sample[key])
#         raise KeyError("Sample must contain one of keys: input/sequence/seq/text/rna.")

#     def __getitem__(self, idx):
#         sample = self.data[idx]
#         src_input = self._extract_sequence(sample).upper().replace("T", "U")
#         src_input = "".join(c for c in src_input if c in self._valid_nt)
#         ids = self.tokenizer.encode(src_input, add_special_tokens=False)
#         ids = [self.tokenizer.bos_token_id] + ids + [self.tokenizer.eos_token_id]

#         if self.max_length is not None:
#             if len(ids) > self.max_length:
#                 ids = ids[: self.max_length]
#                 ids[-1] = self.tokenizer.eos_token_id
#             elif len(ids) < self.max_length:
#                 pad_len = self.max_length - len(ids)
#                 ids = ids + [self.tokenizer.pad_token_id] * pad_len

#         input_ids = torch.tensor(ids, dtype=torch.long)
#         attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
#         return {"input_ids": input_ids, "attention_mask": attention_mask}

#         # ✅ 1. 标准化 RNA（关键）
#         src_input = sample["input"].upper().replace("T", "U")

#         # ✅ 2. 过滤非法字符（强烈建议）
#         src_input = "".join([c for c in src_input if c in ["A", "U", "G", "C", "N"]])

#         # ✅ 3. encode（不带special tokens）
#         ids = self.tokenizer.encode(src_input, add_special_tokens=False)

#         # ✅ 4. 手动加 BOS / EOS
#         if self.tokenizer.bos_token_id is not None:
#             ids = [self.tokenizer.bos_token_id] + ids

#         if self.tokenizer.eos_token_id is not None:
#             ids = ids + [self.tokenizer.eos_token_id]

#         # ✅ 5. 长度控制（更严谨）
#         if self.max_length is not None:
#             if len(ids) > self.max_length:
#                 ids = ids[: self.max_length]
#                 # 强制最后是 EOS
#                 if self.tokenizer.eos_token_id is not None:
#                     ids[-1] = self.tokenizer.eos_token_id
#             else:
#                 pad_len = self.max_length - len(ids)
#                 ids = ids + [self.tokenizer.pad_token_id] * pad_len

#         input_ids = torch.tensor(ids, dtype=torch.long)
#         attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

#         return {
#             "input_ids": input_ids,
#             "attention_mask": attention_mask
#         }


class RNADataset(Dataset):
    """Clean RNADataset implementation used by dataloader import."""

    def __init__(self, raw_datasets, data_type, tokenizer, max_length: int = None):
        self.data = raw_datasets[data_type]
        self.tokenizer = tokenizer
        self.max_length = int(max_length) if max_length is not None else None
        self._valid_nt = {"A", "U", "G", "C", "N"}

        if self.max_length is not None and self.max_length < 2:
            raise ValueError("max_length must be >= 2 so [BOS]/[EOS] can be retained.")

        assert self.tokenizer.bos_token_id is not None
        assert self.tokenizer.eos_token_id is not None
        assert self.tokenizer.pad_token_id is not None

    def __len__(self):
        return len(self.data)

    def _extract_sequence(self, sample):
        for key in ("input", "sequence", "seq", "text", "rna"):
            if key in sample and sample[key] is not None:
                return str(sample[key])
        raise KeyError("Sample must contain one of keys: input/sequence/seq/text/rna.")

    def __getitem__(self, idx):
        sample = self.data[idx]
        src_input = self._extract_sequence(sample).upper().replace("T", "U")
        src_input = "".join(c for c in src_input if c in self._valid_nt)
        ids = self.tokenizer.encode(src_input, add_special_tokens=False)
        ids = [self.tokenizer.bos_token_id] + ids + [self.tokenizer.eos_token_id]

        if self.max_length is not None:
            if len(ids) > self.max_length:
                ids = ids[: self.max_length]
                ids[-1] = self.tokenizer.eos_token_id
            elif len(ids) < self.max_length:
                pad_len = self.max_length - len(ids)
                ids = ids + [self.tokenizer.pad_token_id] * pad_len

        input_ids = torch.tensor(ids, dtype=torch.long)
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class RNACollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        input_ids = [item["input_ids"] for item in batch]

        input_ids = pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id
        )

        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

# Keep public name stable for existing imports.
# RNADataset = RNADatasetFixed
