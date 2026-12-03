# Provenance and adaptation record

- Paper: **NUWA**, DOI `10.1101/2025.11.01.686058`
- Official source repository: `https://github.com/zysxmu/mRNAPilot`
- Source commit used: `5ce080980c62abec3ca9dfc7d73f9ae5ba6b8ece`
- Adaptation date: 2026-11-11

Retained components: BERT-base encoder (12 layers, 768 hidden units, 12 heads,
3072 feed-forward width), masked-language-model pretraining, NUWA's dynamic
masking schedule (0.15 to 0.50), and maximum-entropy iterative mask-predict
generation.

Task-specific changes: the codon vocabulary is replaced by nucleotide tokens;
species token types, supervised contrastive loss, protein conditioning, and
mRNA start/stop-codon constraints are removed. `N` is represented by `[UNK]`.
Lengths are sampled from the empirical ncRNA training distribution, so generated
sequences are variable length (16--200 nt) and output bases are restricted to
`A/U/G/C`.
