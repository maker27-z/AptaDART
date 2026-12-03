# Provenance

- Paper: Jinyuan Sun, Han Li, and Yifan Deng, **RFamLlama: an efficient
  conditional language model for RNA sequence generation across diverse
  structural families**, ICML 2024 Workshop on Efficient and Accessible
  Foundation Models for Biological Discovery.
- Official code: `https://github.com/JinyuanSun/RFamLlama`
- Official large weights: `https://huggingface.co/jinyuan22/RFamLlama-large`
- Adaptation date: 2026-11-13

The official `train.py` defines the large model with hidden size 768, 10 layers,
intermediate size `4 * hidden_size`, 16 key/value heads, causal language-model
loss, learning rate 3e-4, weight decay 0.1, per-device batch size 64, and 20
epochs. Family-control tags are a data-format feature, not an architectural
module; they are omitted for unconditional pretraining on the unlabeled ncRNA
dataset.
