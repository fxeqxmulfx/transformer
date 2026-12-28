module

public import Transformer.InklingMini.Properties

/-!
# Inkling 2 Mini — normalized attention residuals across loop passes

Thinking Machines Lab, *Introducing Inkling 2 Mini*, “Looping design”.
Reference implementation in Transformers at 046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3,
release configuration 7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6.
The corresponding Rust code is in `experiments/inkling_stress/src/text.rs`
and `text/block.rs`.

`Transformer.InklingMini.released` follows all 48 layer visits of the text
decoder from supplied embeddings to final hidden rows. Each block accumulates
its own raw writes. Learned queries read normalized sources at the same token.
A replay restarts from the original prelude, with four gated messages per
middle layer computed from the preceding pair of core sums.

Theorems cover the two-source message formula, the strict mean-square bound
on reads, prefix causality, equivalence to one pass at closed gates and
stability after agreement of consecutive core states. All results use real
arithmetic. Token attention and the expert branch, including their causal
convolutions, are parameters of the residual computation. Vocabulary
projection, finite precision and learning dynamics are outside its scope.
-/
