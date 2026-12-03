# NUWA BERT-only ncRNA adaptation

This adaptation retains NUWA's BERT-base masked-language-model architecture,
dynamic MLM schedule and entropy-guided mask-predict generation. It replaces
the codon vocabulary with nucleotide tokens `A/U/G/C` and removes species
token types, supervised contrastive loss, protein conditioning, and mRNA
start/stop codon constraints.

Input data is loaded from the Hugging Face dataset `input` field. All
3,559,176 training rows are retained: `T` is normalized to `U`, and `N` is
represented by BERT's `[UNK]` token. Generation is restricted to `A/U/G/C`.
Training batches contain sequences of the same length to minimize padding.
