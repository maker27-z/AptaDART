import json
import math
import os
import re
import typing
from typing import Optional

import datasets
import tokenizers
import torch

import utils
from hydra.utils import to_absolute_path
from tokenizer import RNATokenizer
from dataset import RNADataset

LOGGER = utils.get_logger(__name__)


class SAFETokenizerBOSAdapter:
  """SAFE tokenizer.json adapter: exposes [BOS]/[EOS] and maps them to internal [CLS]/[SEP] IDs."""

  _REGEX_PATTERN = r"[AUGCNU]"

  class _SafeSplitter:
    name = "safe"

    def __init__(self, pattern: Optional[str] = None):
      self.regex = re.compile(pattern or SAFETokenizerBOSAdapter._REGEX_PATTERN)

    def tokenize(self, line):
      if isinstance(line, str):
        # change
        tokens = [ch for ch in line if ch in ["A", "U", "G", "C", "N"]]
        return tokens
        # tokens = list(self.regex.findall(line))
        # if "".join(tokens) != line:
        #   raise ValueError(line)
        # return tokens
      idxs = re.finditer(self.regex, str(line))
      return [line[m.start(0):m.end(0)] for m in idxs]

    def split(self, _n, normalized):
      return self.tokenize(normalized)

    def pre_tokenize(self, pretok):
      pretok.split(self.split)

  def __init__(self, tokenizer_json_path: str):
    self.tokenizer_json_path = str(tokenizer_json_path)
    # External: keep consistent with original SMILES flow
    self.bos_token = '[BOS]'
    self.eos_token = '[EOS]'
    self.sep_token = '[SEP]'
    self.cls_token = '[CLS]'
    self.pad_token = '[PAD]'
    self.mask_token = '[MASK]'
    self.unk_token = '[UNK]'
    # Internal tokenizer (lazy loaded for multiprocessing compatibility)
    self._tok = None
    self._internal_bos = None
    self._internal_eos = None

  def __getstate__(self):
    d = dict(self.__dict__)
    d["_tok"] = None
    return d

  def __setstate__(self, d):
    self.__dict__.update(d)

  def _ensure_loaded(self):
    if self._tok is not None:
      return
    if not os.path.isfile(self.tokenizer_json_path):
      raise FileNotFoundError(f"tokenizer.json not found: {self.tokenizer_json_path}")
    with open(self.tokenizer_json_path, "r", encoding="utf-8") as f:
      data = json.load(f)

    custom_pre = bool(data.pop("custom_pre_tokenizer", False))
    data.pop("tokenizer_type", None)
    data.pop("tokenizer_attrs", None)
    tok = tokenizers.Tokenizer.from_str(json.dumps(data, ensure_ascii=False))

    if custom_pre:
      from tokenizers.pre_tokenizers import PreTokenizer
      tok.pre_tokenizer = PreTokenizer.custom(self._SafeSplitter())

    vocab = tok.get_vocab()

    # SAFE uses [CLS]/[SEP] as BOS/EOS by default; also compatible if [BOS]/[EOS] exist
    for cand in ("[CLS]", "[BOS]"):
      if cand in vocab:
        self._internal_bos = cand
        break
    for cand in ("[SEP]", "[EOS]"):
      if cand in vocab:
        self._internal_eos = cand
        break
    if self._internal_bos is None or self._internal_eos is None:
      raise ValueError(
        "SAFE tokenizer missing required BOS/EOS tokens (expected [CLS]/[SEP] or [BOS]/[EOS])"
      )
    self._tok = tok

  @property
  def vocab_size(self) -> int:
    self._ensure_loaded()
    return len(self._tok.get_vocab())

  def get_vocab(self) -> typing.Dict[str, int]:
    self._ensure_loaded()
    return self._tok.get_vocab()

  def _token_to_id(self, token: str) -> int:
    self._ensure_loaded()
    tid = self._tok.token_to_id(token)
    if tid is None:
      raise ValueError(f"token not in vocab: {token}")
    return int(tid)

  @property
  def bos_token_id(self) -> int:
    self._ensure_loaded()
    return self._token_to_id(self._internal_bos)

  @property
  def eos_token_id(self) -> int:
    self._ensure_loaded()
    return self._token_to_id(self._internal_eos)

  @property
  def pad_token_id(self) -> int:
    return self._token_to_id(self.pad_token)

  @property
  def mask_token_id(self) -> int:
    return self._token_to_id(self.mask_token)

  @property
  def unk_token_id(self) -> int:
    return self._token_to_id(self.unk_token)

  def encode(self, text, add_special_tokens: bool = True, **kwargs):
    """Returns List[int] (aligned with existing RNATokenizer.encode)."""
    self._ensure_loaded()
    if isinstance(text, str):
      mapped = text.replace(self.bos_token, self._internal_bos).replace(self.eos_token, self._internal_eos)
      return self._tok.encode(mapped, add_special_tokens=add_special_tokens).ids
    mapped = [
      t.replace(self.bos_token, self._internal_bos).replace(self.eos_token, self._internal_eos)
      for t in text
    ]
    encs = self._tok.encode_batch(mapped, add_special_tokens=add_special_tokens)
    return [e.ids for e in encs]

  def decode(self, ids, skip_special_tokens: bool = False, **kwargs) -> str:
    self._ensure_loaded()
    if hasattr(ids, "tolist"):
      ids = ids.tolist()
    out = self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)
    return out.replace(self._internal_bos, self.bos_token).replace(self._internal_eos, self.eos_token)

  def batch_decode(self, sequences, skip_special_tokens: bool = False, **kwargs) -> typing.List[str]:
    self._ensure_loaded()
    if hasattr(sequences, "tolist"):
      sequences = sequences.tolist()
    outs = self._tok.decode_batch(sequences, skip_special_tokens=skip_special_tokens)
    return [
      s.replace(self._internal_bos, self.bos_token).replace(self._internal_eos, self.eos_token)
      for s in outs
    ]


def get_tokenizer(config):
  tok_path_raw = config.data.tokenizer_name_or_path
  # Hydra switches the cwd to hydra.run.dir; to_absolute_path resolves relative paths based on the "original working directory."
  tok_path = to_absolute_path(os.path.expanduser(tok_path_raw)) if isinstance(tok_path_raw, str) else tok_path_raw
  
  # Prefer local vocab/tokenizer file if provided
  if isinstance(tok_path, str) and os.path.isfile(tok_path):
    if tok_path.endswith(".json"):
      return SAFETokenizerBOSAdapter(tok_path)
    tokenizer = RNATokenizer(tok_path)
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
      raise ValueError(
        "Tokenizer must define [BOS]/[EOS]. "
        "Please ensure vocab contains them and RNATokenizer special tokens are configured."
      )
    return tokenizer

  raise ValueError(f"Could not load tokenizer from {tok_path_raw}.")


class RNALMDataCollator:
  """Batch and pad RNA token sequences to a fixed max_length."""
  def __init__(self, tokenizer, max_length: int):
    self.tokenizer = tokenizer
    self.max_length = int(max_length)

  def __call__(self, batch):
    pad_id = self.tokenizer.pad_token_id
    seqs = [b['input_ids'] for b in batch]
    seqs = [s[:self.max_length] for s in seqs]
    padded = torch.nn.utils.rnn.pad_sequence(
      seqs, batch_first=True, padding_value=pad_id)

    if padded.size(1) < self.max_length:
      diff = self.max_length - padded.size(1)
      padded = torch.nn.functional.pad(padded, (0, diff), value=pad_id)
    elif padded.size(1) > self.max_length:
      padded = padded[:, :self.max_length]

    attn = (padded != pad_id).to(torch.long)
    return {'input_ids': padded, 'attention_mask': attn}


# Backward-compatible alias.
SmilesLMDataCollator = RNALMDataCollator
    

def get_dataloaders(config, tokenizer, skip_train=False,
                    skip_valid=False, valid_seed=None):
  num_gpus = max(1, torch.cuda.device_count())
  if config.trainer.accumulate_grad_batches > 1:
    assert (config.loader.global_batch_size
            == (config.loader.batch_size
                * config.trainer.num_nodes
                * num_gpus
                * config.trainer.accumulate_grad_batches))
    if config.loader.global_batch_size % (
      num_gpus * config.trainer.accumulate_grad_batches) != 0:
      raise ValueError(
        f'Train Global Batch Size {config.loader.global_batch_size} '
        f'not divisible by {num_gpus} gpus with accumulation '
        f'{config.trainer.accumulate_grad_batches}.')
  if config.loader.global_batch_size % (
    num_gpus * config.trainer.accumulate_grad_batches) != 0:
    raise ValueError(
      f'Train Global Batch Size {config.loader.global_batch_size} '
      f'not divisible by {num_gpus} gpus with accumulation '
      f'{config.trainer.accumulate_grad_batches}.')
  if config.loader.eval_global_batch_size % num_gpus != 0:
    raise ValueError(
      f'Eval Global Batch Size {config.loader.eval_global_batch_size} '
      f'not divisible by {num_gpus}.')
  
  data_format = str(getattr(config.data, 'format', 'rna')).lower()
  if data_format not in {'rna', 'smiles'}:
    raise ValueError(f"Unsupported data.format={data_format}. Expected one of: rna, smiles.")

  dataset_path = (
    getattr(config.data, 'dataset_path', None)
    or getattr(config.data, 'rna_path', None)
    or getattr(config.data, 'smiles_path', None)
    or getattr(config.data, 'cache_dir', None)
  )
  if dataset_path is None:
    raise ValueError(
      "Dataset path is missing. Set one of data.dataset_path / data.rna_path / data.smiles_path."
    )

  try:
    abs_dataset_path = to_absolute_path(dataset_path)
  except Exception:
    abs_dataset_path = dataset_path
  dataset_path = abs_dataset_path if utils.fsspec_exists(abs_dataset_path) else dataset_path

  if not utils.fsspec_exists(dataset_path):
    raise FileNotFoundError(
      f"Dataset path not found: {dataset_path}. "
      "Please provide a local HuggingFace datasets.load_from_disk directory."
    )

  LOGGER.info(f"Loading dataset from local disk: {dataset_path}")
  raw_datasets = datasets.load_from_disk(dataset_path)
  
  if skip_train:
    train_loader = None
  else:
    train_set = RNADataset(
      raw_datasets, data_type='train', tokenizer=tokenizer,
      max_length=config.model.length)
    collator = RNALMDataCollator(tokenizer, max_length=config.model.length)
    persistent_workers = config.loader.num_workers > 0
    train_loader = torch.utils.data.DataLoader(
      train_set,
      batch_size=config.loader.batch_size,
      num_workers=config.loader.num_workers,
      pin_memory=config.loader.pin_memory,
      shuffle=not bool(getattr(config.data, 'streaming', False)),
      collate_fn=collator,
      persistent_workers= persistent_workers)
    train_loader.tokenizer = tokenizer

  if skip_valid:
    valid_loader = None
  else:
    if 'validation' in raw_datasets:
      valid_split_name = 'validation'
    elif 'valid' in raw_datasets:
      valid_split_name = 'valid'
    elif 'test' in raw_datasets:
      valid_split_name = 'test'
    else:
      raise ValueError(
        f"Cannot find validation split in dataset. Available splits: {list(raw_datasets.keys())}"
      )
    valid_set = RNADataset(
      raw_datasets, data_type=valid_split_name, tokenizer=tokenizer,
      max_length=config.model.length)
    collator = RNALMDataCollator(tokenizer, max_length=config.model.length)
    persistent_workers = config.loader.num_workers > 0
    valid_loader = torch.utils.data.DataLoader(
      valid_set,
      batch_size=config.loader.eval_batch_size,
      num_workers=config.loader.num_workers,
      pin_memory=config.loader.pin_memory,
      shuffle=False, 
      generator=None,
      collate_fn=collator,
      persistent_workers=persistent_workers)
    valid_loader.tokenizer = tokenizer

  return train_loader, valid_loader


# Samplers adapted from: https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/fault_tolerant_sampler.py


class RandomFaultTolerantSampler(torch.utils.data.RandomSampler):

  def __init__(self, *args, generator=None, **kwargs):
    # TD [2022-07-17]: We don't force the seed to be zero. We generate random seed,
    # which should be reproducible if pl.seed_everything was called beforehand.
    # This means that changing the seed of the experiment will also change the
    # sampling order.
    if generator is None:
      seed = int(torch.empty((), dtype=torch.int64).random_().item())
      generator = torch.Generator().manual_seed(seed)
    kwargs.pop('shuffle', None)
    super().__init__(*args, generator=generator, **kwargs)
    self.counter = 0
    self.restarting = False

  def state_dict(self):
    return {'random_state': self.generator.get_state(),
            'counter': self.counter}

  def load_state_dict(self, state_dict):
    self.generator.set_state(state_dict.get('random_state'))
    self.counter = state_dict['counter']
    # self.start_counter = self.counter
    self.restarting = True

  # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
  # epoch, and subsequent epoch will have very few batches.

  def __iter__(self) -> typing.Iterator[int]:
    n = len(self.data_source)

    self.state = self.generator.get_state()
    indices = torch.randperm(n, generator=self.generator).tolist()

    if not self.restarting:
      self.counter = 0
    else:
      indices = indices[self.counter:]
      self.restarting = False

    for index in indices:
      self.counter += 1
      yield index

    self.counter = 0


class FaultTolerantDistributedSampler(torch.utils.data.DistributedSampler):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.counter = 0
    self.restarting = False

  def state_dict(self):
    return {'epoch': self.epoch, 'counter': self.counter}

  def load_state_dict(self, state_dict):
    self.epoch = state_dict['epoch']
    self.counter = state_dict['counter']
    self.restarting = True

  # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
  # epoch, and subsequent epoch will have very few batches.
  def __iter__(self):
    if self.shuffle:
      # deterministically shuffle based on epoch and seed
      g = torch.Generator()
      g.manual_seed(self.seed + self.epoch)
      indices = torch.randperm(len(self.dataset), generator=g).tolist()  # type: ignore[arg-type]
    else:
      indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

    if not self.drop_last:
      # add extra samples to make it evenly divisible
      padding_size = self.total_size - len(indices)
      if padding_size <= len(indices):
        indices += indices[:padding_size]
      else:
        indices += (indices * math.ceil(
          padding_size / len(indices)))[:padding_size]
    else:
      # remove tail of data to make it evenly divisible.
      indices = indices[:self.total_size]
    assert len(indices) == self.total_size

    # subsample
    indices = indices[self.rank:self.total_size:self.num_replicas]
    assert len(indices) == self.num_samples

    if not self.restarting:
      self.counter = 0
    else:
      indices = indices[self.counter:]
      self.restarting = False

    for index in indices:
      self.counter += 1
      yield index

    self.counter = 0
