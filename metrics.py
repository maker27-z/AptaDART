import torch
from torch import Tensor
import torchmetrics
import typing
from typing import Union
import transformers
import os
import warnings
import torch.nn.functional as F
from tqdm import tqdm
import math
# import tensorflow as tf

LOG2 = torch.log(torch.tensor(2.0))

class NLL(torchmetrics.aggregation.MeanMetric):
  pass

class BPD(NLL):
  def compute(self) -> Tensor:
    """Computes the bits per dimension.

    Returns:
      bpd
    """
    return self.mean_value / self.weight / LOG2

class Perplexity(torchmetrics.Metric):
    def __init__(self):
        super().__init__()
        self.add_state("score", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, val, mask=None):
        # Keep the same signature style as other masked token metrics so
        # MetricCollection.update(val, token_mask) works for all metrics.
        if mask is None:
            self.score += val.sum()
            self.total += torch.tensor(val.numel(), device=val.device, dtype=self.total.dtype)
            return

        mask = mask.to(val.dtype)
        self.score += (val * mask).sum()
        self.total += mask.sum().to(self.total.dtype)

    def compute(self):
        avg_nll = self.score / torch.clamp(self.total, min=1)
        return torch.exp(avg_nll)

class NFEs(torchmetrics.aggregation.MeanMetric):
  pass

class Metrics:
    def __init__(self, config=None) -> None:
        self.config=config
        metrics = torchmetrics.MetricCollection({
            'nll': NLL(), 'bpd': BPD(), 'ppl': Perplexity()})
        if hasattr(config, 'block_size'):
            self.block_size = config.block_size
        else:
            self.block_size = config.model.length

        # change add
        self.predictor = None
        if hasattr(config, "predictor_path") and config.predictor_path is not None:
            self.predictor = tf.saved_model.load(config.predictor_path)
        self.nfes = NFEs()
        self.train_nlls = metrics.clone(prefix='train/')
        self.valid_nlls = metrics.clone(prefix='val/')
        self.gen_ppl = Perplexity()
        self.gen_entropy = NLL()
        self.gen_ppls, self.gen_nfes, self.gen_entropies, self.gen_lengths \
        = [], [], [], []

        self.sampling_eps = config.training.sampling_eps
        if getattr(config.algo, 'clip_search_delta', None):
            self.clip_search_delta = config.algo.clip_search_delta
        self.valid_vars = {self.sampling_eps: []}
        if getattr(config.algo, 'var_min', None):
            self.valid_vars = self.init_valid_vars()
        self.eval_ppl_batch_size = \
        self.config.eval.perplexity_batch_size
        
        self.tokenizer = None

    # change add
    def _decode_ids(self, input_ids):
        if self.tokenizer is None:
            return None
        seq = self.tokenizer.decode(input_ids, skip_special_tokens=True)
        return seq.replace(" ", "")  # 变成 ATCG string

    def _gc_content(self, seq):
        if len(seq) == 0:
            return 0.0
        gc = seq.count('G') + seq.count('C')
        return gc / len(seq)


    def _length_penalty(self, seq):
        target = getattr(self.config, "target_length", 100)
        return -abs(len(seq) - target) / target

    def _kozak_score(self, seq):
        # 简化版 Kozak: GCCRCCaugG
        if "ATG" not in seq:
            return 0.0
        idx = seq.find("ATG")
        left = seq[max(0, idx-6):idx]
        score = 0.0
        if len(left) >= 3 and left[-3] in ["A", "G"]:
            score += 0.5
        if len(left) >= 1 and left[-1] == "G":
            score += 0.5
        return score

    def _predictor_score(self, seq):
        if self.predictor is None:
            return 0.0
        
        # 假设输入 one-hot 或 token
        # 这里给你通用 placeholder（你需根据模型调整）
        import numpy as np

        seq = seq.upper().replace("U", "T")
        vocab = {'A':0,'T':1,'C':2,'G':3}
        x = np.zeros((1, len(seq), 4))

        for i, c in enumerate(seq):
            if c in vocab:
                x[0, i, vocab[c]] = 1

        outputs = self.predictor(x)
        
        # 默认取第一个输出
        return float(outputs[list(outputs.keys())[0]].numpy()[0])

    def compute_utr_reward(self, input_ids):
        seq = self._decode_ids(input_ids)
        if seq is None or len(seq) == 0:
            return 0.0

        gc = self._gc_content(seq)
        length = self._length_penalty(seq)
        kozak = self._kozak_score(seq)
        pred = self._predictor_score(seq)

        # ===== 核心 reward =====
        reward = (
            0.3 * gc +
            0.2 * length +
            0.2 * kozak +
            0.3 * pred
        )

        return reward

    def init_valid_vars(self):
        eps = self.sampling_eps
        if self.block_size > 1:
            eps = self.sampling_eps
            self.valid_vars = {(eps, 1): []}
        for width in self.config.algo.clip_search_widths:
            for i in torch.arange(0, 1 - width + self.clip_search_delta, self.clip_search_delta):
                min = torch.clamp(i, min=self.sampling_eps).item()
                max = torch.clamp(i + width, min=self.sampling_eps).item()
                self.valid_vars[(min, max)] = []
        else:
            eps = self.sampling_eps
            self.valid_vars = {
                (eps, 1): [],
                (1, 1): []}


    def to(self, *args, **kwargs):
        self.train_nlls = self.train_nlls.to(*args, **kwargs)
        self.valid_nlls = self.valid_nlls.to(*args, **kwargs)
        self.gen_ppl = self.gen_ppl.to(*args, **kwargs)
        self.nfes = self.nfes.to(*args, **kwargs)
        self.gen_entropy = self.gen_entropy.to(*args, **kwargs)

    def reset(self):
        self.gen_ppls, self.gen_nfes, self.gen_entropies, self.gen_lengths \
        = [], [], [], []
        self.train_nlls.reset()
        self.valid_nlls.reset()
        self.gen_ppl.reset()
        self.gen_entropy.reset()
        self.nfes.reset()
        if getattr(self.config.algo, 'var_min', None):
            self.init_valid_vars()
