Even for division modulo 97, it remains open whether a single uninterrupted
run of the full Argand model formalized in Lean, trained with bias-corrected
AdamW from its stock random initialization, learns all hidden answers permanently with probability
greater than 3/4. Permanent recovery means that from some training step onward,
the correct token has a strictly higher logit than every other token on every
held-out input.

The native decoder uses additive complex residuals and the RMS placement of
Rotate90 mask 92 in the FFN and readout. [Native Argand architecture](experiments/argand/ARGAND.md)

For division modulo 97 in real arithmetic, **3 of 5 equally weighted milestones
are complete (60%)**. Lean proves that the observed equations identify the target
within its class, that Argand at width 64 can represent it, and that two bounds
on AdamW training imply the recovery guarantee above. The two open milestones
are to bound the change in the recovery certificate along actual AdamW updates
after burn-in and to bound the expected error in that estimate under the stock
training law.

For multivariable tasks, it remains open which dependencies among individual
input coordinates Argand learns to recover from the observed input–output pairs
under its stock AdamW training protocol.

## Wow

**The published Exclusive Self Attention (XSA) algorithm can retain the value
it is meant to erase.** When attention returns the current token's own nonzero
value $v$, the orthogonal projection should give zero. If the norm of $v$ is
half the normalization threshold, Algorithm 1 returns $3v/4$ even in exact
arithmetic. Above the threshold, floating-point cancellation also matters.
Replaying four modular-arithmetic checkpoints with identical weights in FP32
and FP64 changed 7 of 16 predictions on repeated-token inputs.
[Lean counterexample](src/Transformer/GPTMini/Sparsemax/Clipping.lean#L28) ·
[Checkpoint replay](experiments/modular_composition/README.md#residual-and-numerical-follow-up) ·
[Replay measurements](experiments/modular_composition/precision_diagnostics.json)

capri-mini is the real width-32 Rotate90 model with mask 92 and Gaussian
initialization with variance `2/32` for the embedding and original FFN.
Its projected variant exposes the inner FFN width as a separate hyperparameter.
The Lean models also expose the additive middle-layer pass budget for depths
of three or more.
[Model and launch commands](experiments/rotate90_analytic/README.md#capri-mini) ·
[Middle-layer loop](experiments/rotate90_analytic/README.md#middle-layer-loop)

**Rotate90 with the same Peri-Norm feed-forward block peaked at 94.67% in
one run and reached 100% in another.** With seed
11, width-32 Rotate90 trained on half the division table modulo 97. The
control used RMSNorm on the feed-forward input and the final residual sum. It
answered all 4,656 held-out equations correctly at AdamW update 580. The only
change was to add a parameter-free RMSNorm after ReLU, just before the
residual addition. With the same initial weights and minibatches, the best
score in 10,000 updates was 4,408 of 4,656 (94.67%), at update 9,599.
[Matched Rotate90 runs](experiments/rotate90_analytic/README.md#normalizing-the-w32-fast-ffn-output)

Applying RMSNorm to both arguments of each vector sum took the same seed to
4,650 of 4,656 (99.87%). With raw class rows the model first crossed 99% at
update 1,523. Normalized class rows reached the same peak and first crossed
99% at update 5,616. [Class-row comparison](experiments/rotate90_analytic/README.md#pre-normalizing-both-w32-sums)

With raw operand and class rows, RMSNorm on both inputs to the residual
addition, and zero weight decay on E, the model solved all 9,312 equations at
update 9,009. With decay 0.0001 on E it missed one held-out equation at its
best. Both runs used decay 0.0001 on the feed-forward weights.
[Embedding decay comparison](experiments/rotate90_analytic/README.md#operand-normalization-and-embedding-weight-decay)

With RMSNorm only on the final residual sum, W32 reached 100% on both halves
at update 1,584. A restartable sweep tests all 512 placements across nine
sites with the same seed and a 3,000-update limit.
[Sweep commands and live reports](experiments/rotate90_analytic/README.md#exhaustive-rmsnorm-sweep)
