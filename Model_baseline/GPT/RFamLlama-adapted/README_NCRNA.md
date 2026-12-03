# RFamLlama-large ncRNA adaptation

This adaptation retains the RFamLlama-large causal LLaMA/GPT-style decoder:
10 layers, hidden size 768, gated intermediate size 3072, 32 attention heads,
16 key/value heads, RoPE, RMSNorm, and causal next-token pretraining. The model
contains 88,502,016 parameters with the ncRNA vocabulary.

Rfam family tags are removed because the target dataset has no family labels.
Each sequence is represented as `BOS, nucleotide tokens, EOS`; `T` is normalized
to `U`, and `N` is represented by `[UNK]`. All 3,559,176 training rows are
retained. Generation is unconditional, variable length (16--200 nt), and
restricted to canonical `A/U/G/C` outputs.

Training follows the official RFamLlama settings: per-device batch size 64,
learning rate 3e-4, weight decay 0.1, fp16, and 20 epochs. Engineering additions
are DDP, gradient checkpointing, atomic checkpointing, exact resume support, and
single-GPU generation timing.
