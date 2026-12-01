# Division mod 97 under the author's Adam and AdamW

Does the transformer of arXiv:2201.02177 (Power et al.), trained on half of the division table
mod 97 exactly as the author's code trains it, come to answer every held-out equation: under
Adam without weight decay within the `10⁶` updates of the paper's Figure 1, and under AdamW
with weight decay 1 within the `10⁵` updates of its default setting?

[PROTOCOL.md](PROTOCOL.md) pins the task, the model, the loss, the optimizer and the sampler
to the paper and to openai/grok at `3d64b1d8`, lists where the two disagree, and fixes the
recorded steps, the terminal window and the outcome classes. It was frozen before training.

## Runs

| Cohort | Optimizer | Weight decay | Updates | Seeds | Supervised tokens |
| --- | --- | ---: | ---: | --- | --- |
| `adam` | Adam | 0 | 1 000 000 | 0, 1, 2 | answer and closing `<\|eos\|>` (the code's loss) |
| `adamw` | AdamW | 1 | 100 000 | 0, 1, 2 | answer and closing `<\|eos\|>` |
| `adamw --answer-only` | AdamW | 1 | 100 000 | 0, 1, 2 | answer alone (the paper's wording) |
| `adam`, loss in doubles | Adam | 0 | 1 000 000 | 0, 1, 2 | answer and closing `<\|eos\|>`; the trainer of commit `b8ff967f` |
| `adam --flush-from 100000` | Adam | 0 | 1 000 000 | 0, 1, 2 | answer and closing `<\|eos\|>`; subnormals flushed to zero after update 100 000 (Amendment 2) |

Equal seeds have equal splits, initial parameters and batches in every cohort. Seed 0 has the
split of the author's code.

## Commands

The trainer is native Rust; its matrix products run Kernite's blocked x86 kernel (AVX2 and
FMA). Kernite is expected at `/home/misha/rust_projects/kgen`, clean at
`a1b6bc2c956e1a5f35960e26b209e1b6c213096c`; `check` refuses any other state.

```sh
cd experiments/grok_division
cargo test --offline --release           # 57 tests: trainer 37, `numerator` 2, `quotient` 18
cargo build --offline --release
target/release/grok-division check       # pins, split fingerprints, f32 model against the model in doubles
target/release/grok-division bench 8     # the time of an update
for seed in 0 1 2; do
  target/release/grok-division run adamw $seed runs/adamw-seed$seed --threads 8
  target/release/grok-division run adam $seed runs/adam-seed$seed --threads 8
  target/release/grok-division run adamw $seed runs/adamw-answer-seed$seed --threads 8 \
    --answer-only
done
# Amendment 2: the Adam runs go on from their update 100000 with subnormals flushed to zero
for seed in 0 1 2; do
  target/release/grok-division run adam $seed runs/adam-flush-seed$seed --threads 8 \
    --flush-from 100000 --adopt runs/adam-seed$seed
done
target/release/grok-division report runs/*-seed*
target/release/diagnose runs/adamw-seed1 1 10000 50000   # what checkpoints do at the answer
target/release/numerator runs/*-seed*    # the held-out equations with numerator zero
target/release/numerator --list runs/adamw-seed1   # its evaluations with one of them wrong
target/release/quotient runs/adamw-seed0 # how far its checkpoints are from quotient-equivariance
for run in runs/adamw-seed? runs/adamw-answer-seed? runs/adam-flush-seed?; do
  target/release/quotient --enclose $run # the same, and enclosures of the real-valued logits
done
```

`diagnose RUN SEED STEP...` reads checkpoints with the model in doubles: accuracy on 512
training equations, the hidden units that fire, the entropy of the attention, what the
normalizations divide by, and the norms of the parameter groups. It is a second binary and
does not change the trainer or its source fingerprint.

`numerator RUN...` reads the held-out predictions that a run recorded at every evaluation and
counts the wrong answers among the equations `0 / y = 0`; with `--list` it prints the
evaluations that have one of them wrong. It is a third binary, shares only the constants of
the data with the trainer, and refuses a run where its count over all held-out equations
differs from the trainer's at any evaluation.

`quotient RUN [STEP...]` computes the logits at `=` of all 9312 equations at checkpoints of a
run, with the model in doubles, and measures how far they are from moving with a scaling of
the numerator and the denominator; the two sections on it below say what it prints. It is a
fourth binary and reads checkpoints through `src/checkpoint.rs`, as `diagnose` does; neither
file is among the trainer's sources. With `--enclose` it also computes, by `src/enclosure.rs`,
two doubles that each logit of the decoder in exact reals lies between, and repeats its counts
and the test of the certificate on those ends; the third section on it says how. That file is
not among the trainer's sources either; 10 of the 18 tests of `quotient` are that file's.

Two tests of the trainer were added after the runs. `hidden_units_at_zero_pass_no_gradient`
holds both models to the source's derivative 0 of the ReLU at 0, where the loss has a kink.
`run_splits_label_every_residue` checks that in each of the three splits every residue is the
answer of a training equation: where a split fails that, the held-out accuracy of a run does
not tend to 1 (`fb8d3dc51:review/grok_division_convergence.md`, section 2). Both are in `src/tests.rs`,
which the trainer's source fingerprint does not cover.

A run resumes from its last checkpoint when the command is repeated, on any number of
threads, and is then bit for bit the run that was not stopped. `runs/` is ignored by git.

A run resumes only under an executable of the source fingerprint in its `run.json`. The
cohorts `adamw`, `adamw --answer-only` and `adam` were made by the trainer of commit
`f6217024` (fingerprint `2c65fc45…`), and `adam --flush-from 100000` by that of `2861df33`
(`955d5bf5…`), which is the present one; Amendment 2 compares the two executables.

The retained checkpoints give the recorded runs again. On 2026-11-12 each of the nine
complete runs was replayed for 1000 updates from its last checkpoint but one (updates 90 000
and 950 000), in a copy, on 4 threads, by the executable of its fingerprint. In every one the
record of the next evaluation, its held-out predictions and its margins are the cohort's byte
for byte, the seconds apart; among them is the record of update 91 000 of `adamw`, seed 1,
where training accuracy is 0.04.

```sh
mkdir replay
cp runs/adamw-seed1/{run.json,heldout.txt,history.jsonl,heldout_*.bin} replay/
cp runs/adamw-seed1/checkpoint-0090000.bin replay/
target/release/grok-division run adamw 1 replay --threads 4 --stop-after 1000
record() { grep '"step":91000,' $1/history.jsonl | sed 's/,"seconds":[^}]*//'; }
diff <(record replay) <(record runs/adamw-seed1)        # line 185 of the history
cmp <(tail -c 4656 replay/heldout_predictions.bin) \
  <(dd if=runs/adamw-seed1/heldout_predictions.bin bs=4656 skip=184 count=1 status=none)
cmp <(tail -c 18624 replay/heldout_margins.bin) \
  <(dd if=runs/adamw-seed1/heldout_margins.bin bs=18624 skip=184 count=1 status=none)
```

Hardware and precision. The runs were made on two Xeon E5-2680 v4 (28 cores, 56 threads),
several at a time on 4 to 16 threads each; a run of 10⁵ updates took 4750 to 6360 s, and the
9 · 10⁵ flushed updates of an `adam` run 20 040 to 20 140 s, the three runs at a time, on 8
threads to update 150 000 and on 16 after it. All training arithmetic is `f32` on the CPU,
in the order that PROTOCOL.md fixes, with gradual underflow unless `--flush-from` is given.
The machine's GPU, a GeForce GTX 1050 with 2 GiB, was not used.

## Findings

State on 2026-11-12: the cohorts `adamw`, `adamw --answer-only` and
`adam --flush-from 100000` are complete. The `adam` runs were stopped at updates 114 000,
131 000 and 100 000 (seeds 0, 1, 2) and were continued as `adam --flush-from 100000`
(Amendment 2) to update 1 000 000. The numbers are those of `report`, of `numerator`, of
`quotient` and of `history.jsonl`. Accuracy is the answer's, on the 4656 training or the 4656
held-out equations; a guess among the 97 residues has 1.0%.

### AdamW with weight decay 1, 10⁵ updates: perfect held-out accuracy is reached and lost

| Cohort | Seed | Training ≥ 99%, first | Held-out ≥ 99%, first | Every held-out answer right: evaluations (first to last) | Held-out ≥ 99%, last | Held-out in the window: least / mean / largest | Final training / held-out |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `adamw` | 0 | 1500 | 3100 | 57 (3300 to 40 000) | 59 000 | 0.102 / 0.134 / 0.150 | 0.134 / 0.102 |
| `adamw` | 1 | 1100 | 3200 | 62 (3600 to 47 000) | 47 000 | 0.025 / 0.094 / 0.116 | 0.150 / 0.106 |
| `adamw` | 2 | 3600 | 4300 | 37 (5300 to 30 000) | 44 000 | 0.068 / 0.221 / 0.338 | 0.330 / 0.265 |
| `adamw --answer-only` | 0 | 1200 | 3800 | 41 (4400 to 26 000) | 26 000 | 0.243 / 0.412 / 0.444 | 0.578 / 0.431 |
| `adamw --answer-only` | 1 | 1000 | 3100 | 78 (3700 to 61 000) | 80 000 | 0.263 / 0.482 / 0.624 | 0.672 / 0.624 |
| `adamw --answer-only` | 2 | 3000 | 9200 | none (best 0.9981) | 99 000 | 0.505 / 0.891 / 0.997 | 0.983 / 0.947 |

Each run has 194 evaluations; the window is the 11 of updates 90 000 to 100 000.

- By the protocol's classes all six runs are *not generalized within the budget*: no seed has
  99% in its whole window, and none has every held-out answer right from some step on.
- By the paper's two measures every run generalizes. The first step with 99% validation
  accuracy (the paper's Figure 1, center) is between 3100 and 9200, and the best validation
  accuracy within the budget (its Figure 2, right) is 1 in five runs and 0.9981 in the sixth.
  The paper's measures do not ask that the accuracy is kept, and here it is not.
- What is lost is the fit, not the generalization alone: training accuracy falls with the
  held-out accuracy, to between 0.13 and 0.98 at the last update. The loss is not one event.
  Between its first and its last evaluation with at least 99%, each run already has
  evaluations below 90%, 8 to 31 of them among 79 to 140, and it recovers from these. After
  the last such evaluation the largest held-out accuracy of the six runs is 0.153, 0.120,
  0.981, 0.460, 0.974 and 0.947.
- Training on the answer alone (the paper's wording, deviation D2) does not remove the
  instability. Its seeds lose less: the window's mean is 0.41, 0.48 and 0.89 against 0.13,
  0.09 and 0.22.

What the checkpoints of `adamw`, seed 1, show on 512 training equations (`diagnose`):

| Update | Accuracy | Readout norm | Gains of block 0: mean of the first, of the second | Divisors of the normalizations of block 0, of block 1 | Attention entropy of block 1 (largest 1.609) |
| ---: | ---: | ---: | --- | --- | ---: |
| 10 000 | 1.000 | 20.3 | 0.009, 0.036 | 0.200 and 0.022, 0.021 and 0.019 | 1.066 |
| 40 000 | 0.930 | 21.4 | 0.005, 0.016 | 0.190 and 0.017, 0.026 and 0.012 | 1.041 |
| 50 000 | 0.152 | 43.9 | 0.001, 0.001 | 0.356 and 0.009, 0.017 and 0.015 | 1.609 |
| 100 000 | 0.148 | 39.9 | 0.002, −0.001 | 0.430 and 0.009, 0.017 and 0.010 | 1.609 |

The code has one parameter group, so weight decay 1 also acts on the gains of the
normalizations and on the embedding. Already at update 10 000, with every answer right, the
gains of the first block are near 0.01, and three of the four normalizations divide by a
standard deviation near 0.02, six times the floor `sqrt(1e-5) = 0.003` that their epsilon
sets. After the loss of accuracy the readout's norm has doubled, the second gain of the first
block is 0.001, and the attention of the second block is uniform over the five positions it
sees. This describes the state before and after; it does not prove what causes the loss.

### Adam without weight decay: the first 10⁵ updates

- Training accuracy first reaches 99% at updates 800, 700 and 900 (seeds 0, 1, 2): the
  paper's "close to perfect at < 10³ optimization steps".
- Held-out accuracy at update 100 000 is 0.031, 0.112 and 0.030, with training accuracy at
  least 0.999: the paper's "very little evidence of any generalization until 10⁵ steps". It
  rises slowly: 0.024, 0.044 and 0.024 at update 50 000.
- Whether it reaches the level of Figure 1 "close to 10⁶ steps" is what the cohort
  `adam --flush-from 100000` measures, in the next section.

### Adam without weight decay, 10⁶ updates: one seed of three reaches 99%

The cohort `adam --flush-from 100000`: the `adam` runs from their update 100 000, with
subnormals flushed to zero (Amendment 2). Held-out accuracy:

| Update | Seed 0 | Seed 1 | Seed 2 |
| ---: | ---: | ---: | ---: |
| 100 000 | 0.031 | 0.112 | 0.030 |
| 200 000 | 0.045 | 0.387 | 0.056 |
| 300 000 | 0.064 | 0.657 | 0.090 |
| 400 000 | 0.093 | 0.866 | 0.164 |
| 500 000 | 0.117 | 0.944 | 0.235 |
| 600 000 | 0.152 | 0.985 | 0.339 |
| 700 000 | 0.159 | 0.993 | 0.436 |
| 800 000 | 0.199 | 0.992 | 0.566 |
| 900 000 | 0.240 | 0.994 | 0.671 |
| 1 000 000 | 0.261 | 0.998 | 0.814 |

| Seed | Held-out ≥ 99%, first | Held-out ≥ 99% from | Every held-out answer right | Held-out in the window: least / mean / largest | Most wrong answers in the window | Final training / held-out | Outcome |
| ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| 0 | never | never | never (best 0.272) | 0.224 / 0.247 / 0.272 | 3612 | 1.000 / 0.261 | not generalized within the budget |
| 1 | 623 000 | 785 000 | never (best 0.9991) | 0.9918 / 0.9964 / 0.9991 | 38 | 1.000 / 0.998 | at least 99% |
| 2 | never | never | never (best 0.814) | 0.659 / 0.734 / 0.814 | 1589 | 1.000 / 0.814 | not generalized within the budget |

Each run has 1094 evaluations; the window is the 101 of updates 900 000 to 1 000 000.

- By the protocol's classes seed 1 is *at least 99%*, and seeds 0 and 2 are *not generalized
  within the budget*. No seed is *exact*: no evaluation of any seed has every held-out answer
  right, and the best one, of seed 1 at update 966 000, has 4 wrong answers of 4656.
- Seed 1 is the course of the paper's Figure 1 (left): little held-out accuracy at 10⁵
  updates, 0.112, and more than 99% before 10⁶. It first has 99% at update 623 000 and keeps
  it from update 785 000; between the two, 46 of its 162 evaluations are below 99%, the least
  0.980.
- Seeds 0 and 2 rise through the whole budget and end at 0.261 and 0.814; seed 2 has its best
  value at the last update. Whether they reach 99% later is not measured.
- Training accuracy does not stay at 1. After update 100 000 it is below 1 at 78, 62 and 112
  of the 901 evaluations (seeds 0, 1, 2), the least 0.9963, 0.9942 and 0.9936, and in the
  window the training cross-entropy of the answer is as large as 0.005, 0.075 and 0.009.
  These are the loss spikes of Amendment 2. Unlike under AdamW the fit comes back: the final
  training accuracy is 1 in the three runs.
- After update 100 000 the cohort does not have the source's arithmetic (next section). With
  gradual underflow the runs exist to updates 114 000, 131 000 and 100 000 only.

### The held-out equations with numerator zero

Of the 96 equations `0 / y = 0`, 51, 54 and 53 are held out (seeds 0, 1, 2). The table has
the nine runs that reached their budget; "later" is after the first evaluation with every one
of these equations right.

| Cohort | Seed | All right first at | All right from | Evaluations with all right | Later with one wrong: all, with the training set fitted | Window: all right, most wrong | Last update: wrong of them, of all |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `adamw` | 0 | 50 | 25 000 | 186 of 194 | 5, 0 | 11 of 11, 0 | 0, 4179 |
| `adamw` | 1 | 200 | 99 000 | 182 of 194 | 7, 0 | 9 of 11, 54 | 0, 4162 |
| `adamw` | 2 | 100 | 90 000 | 181 of 194 | 9, 0 | 11 of 11, 0 | 0, 3420 |
| `adamw --answer-only` | 0 | 50 | 38 000 | 189 of 194 | 2, 0 | 11 of 11, 0 | 0, 2651 |
| `adamw --answer-only` | 1 | 100 | 63 000 | 187 of 194 | 3, 0 | 11 of 11, 0 | 0, 1750 |
| `adamw --answer-only` | 2 | 100 | 63 000 | 187 of 194 | 3, 0 | 11 of 11, 0 | 0, 248 |
| `adam --flush-from 100000` | 0 | 50 | 998 000 | 877 of 1094 | 214, 190 | 77 of 101, 2 | 0, 3439 |
| `adam --flush-from 100000` | 1 | 200 | never | 787 of 1094 | 302, 285 | 13 of 101, 7 | 2, 9 |
| `adam --flush-from 100000` | 2 | 100 | 961 000 | 985 of 1094 | 105, 87 | 81 of 101, 3 | 0, 864 |

- These equations are answered first. Every one is right at update 50 to 200, where 67 to 96
  of the 4656 held-out answers are right and they are more than half of those.
- Under AdamW they are wrong only where training equations are. The later evaluations with
  one of them wrong are 5, 7 and 9 for `adamw` and 2, 3 and 3 for `adamw --answer-only`. Each
  has training equations wrong, with training accuracy at most 0.953, and they are few of the
  95 to 130 later evaluations that have. At the last update none of them is wrong in the six
  runs, while 248 to 4179 of all held-out answers are. One window has such evaluations:
  `adamw`, seed 1, at updates 91 000 (all 54 wrong, training accuracy 0.040) and 98 000 (23
  wrong, 0.070).
- Under Adam they are wrong with the training set fitted: 190, 285 and 87 later evaluations
  have every training equation right and one of them wrong, at most 3, 7 and 3 of them at
  once. No seed keeps them to the end of the budget: in the window all are right at 77, 13
  and 81 of the 101 evaluations.
- Seed 1 of Adam, the seed with 99% held-out accuracy, has them wrong more often as it
  generalizes: at 10, 10, 6, 2, 16, 31, 64, 68 and 88 of the 100 evaluations of the second to
  the last tenth of the run. In its window they are 265 of its 1676 wrong answers, 16%, and
  1.2% of its held-out equations, and 2 of the 9 wrong answers of its last update are of this
  kind. In the windows of seeds 0 and 2 they are 29 of 353 997 and 29 of 124 913.

### The decoders that answer every equation are not quotient-equivariant

Exploratory: measured on the retained checkpoints after the runs, and no part of the protocol.

Scaling the numerator by `s` and the denominator by `t`, both nonzero, sends `a / b = c` to
`(s a) / (t b) = (s / t) c`. If the logits at `=` moved with the equation, the residue `r` to
`(s / t) r` and the other 142 tokens staying, two right training answers would give all the
rest: the equations with a nonzero numerator are one orbit of the scalings and those with
numerator zero the other. `quotient` measures the distance to that. It relabels every row of
logits to the first equation of its orbit and takes a training equation as the anchor. The
anchor's structural error `ε` is the least number such that every relabelled row of the orbit
is within `ε` of the anchor's in every token, one constant added to each row; every margin of
the orbit is then at least the anchor's less `2 ε`. The anchor reported is the best of the
orbit's training equations, and the model is the one in doubles at the checkpoint's parameters.
The bound, and that a positive value on both orbits gives every answer, are proved in Lean for
any logits: `margin_sub_le_of_abs_sub_le` and `predict_eq_residueToken_of_two_anchors`
(`src/Transformer/Grokking/Protocol/MarginTransfer.lean`, `QuotientTransfer.lean`). The
architecture can meet the certificate: `solver` (`SolverParams.lean`) is a point of the
parameter space of this decoder, built and not trained, whose logits are certified with the
error `1/52200` against margins of at least `1/900` (`solver_certified`). What is measured
below is therefore a property of the trained parameters.

Of the 117 checkpoints of the nine complete runs, nine answer all 9312 equations, all of them
under AdamW. Their orbit of nonzero numerators, 9216 equations:

| Cohort | Seed | Update | Least margin | Anchor's margin | `ε` | Anchor's margin less `2 ε` | Median error of a row | Rows within half the anchor's margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adamw` | 0 | 30 000 | 3.50 | 5.02 | 4.12 | −3.23 | 3.24 | 914 |
| `adamw` | 0 | 40 000 | 3.56 | 5.39 | 5.57 | −5.75 | 4.03 | 1002 |
| `adamw` | 2 | 20 000 | 1.03 | 5.20 | 4.85 | −4.50 | 2.98 | 2226 |
| `adamw` | 2 | 30 000 | 0.37 | 5.27 | 5.08 | −4.90 | 3.32 | 1027 |
| `adamw --answer-only` | 0 | 10 000 | 1.94 | 6.30 | 4.23 | −2.15 | 2.07 | 8880 |
| `adamw --answer-only` | 1 | 20 000 | 3.19 | 5.86 | 4.07 | −2.28 | 2.35 | 7976 |
| `adamw --answer-only` | 1 | 40 000 | 0.57 | 5.86 | 5.53 | −5.19 | 3.06 | 3778 |
| `adamw --answer-only` | 1 | 50 000 | 2.51 | 6.42 | 4.86 | −3.29 | 2.99 | 5985 |
| `adamw --answer-only` | 1 | 60 000 | 1.44 | 5.52 | 4.86 | −4.19 | 2.73 | 4854 |

- No checkpoint is certified on this orbit: the anchor's margin less `2 ε` is negative at all
  117, and −2.15 at the most. At the nine checkpoints of the table `ε` is 4.07 to 5.57, as
  large as the margins. The error is among the residues: over the 97 residue tokens alone it
  is the same number, and no other token comes within 5.0 of the largest residue logit there.
- It is not one stray equation. The median error of a row is 2.07 to 4.03, and the best
  anchor has 914 to 8880 of the 9216 rows within half its margin. The cohort trained on the
  answer alone is the closer to the symmetry: 3778 to 8880 rows, against 914 to 2226.
- On the orbit of numerator zero the symmetry asks for equal logits on the 96 nonzero
  residues. One of the nine checkpoints is certified there (`adamw`, seed 0, update 30 000:
  a margin of 7.15 less twice 3.12); the others have 5.23 to 9.11 less twice 4.79 to 10.80.
- So these decoders answer every equation, with a least margin of 0.37 to 3.56, and their
  logits are not a function of the quotient to the precision that lets two training answers
  certify the others. A certificate of held-out answers from quotient-equivariant logits and
  two anchors does not apply to any checkpoint here; the next section gives every held-out
  equation its own anchor.
- The model in doubles gives the decisions that the runs recorded in `f32`: all 4656 held-out
  predictions at 110 of the 117 checkpoints, and 4655 at the other seven.

### A training anchor for each held-out equation certifies five of the nine

Exploratory: measured on the retained checkpoints on 2026-11-12, after the measurement above
and because of it, and no part of the protocol.

One anchor for a whole orbit asks more than the answers need. In
`heldout_accuracy_eq_one_of_training_anchors`
(`src/Transformer/Grokking/Protocol/HeldOutCertificate.lean`) every held-out equation has its
own training anchor and its own error: if the equation's relabelled row is within `ε` of the
anchor's, one constant added, and the anchor's margin is above `2 ε`, the equation is answered,
and the held-out accuracy is 1 once every held-out equation has such an anchor. For each
held-out equation `quotient` tries every training equation of its orbit as the anchor, on the
orbit of numerator zero with each of the 96 relabellings of the equation, and keeps the largest
margin less `2 ε`. `nearest_certified` counts the held-out equations where that is positive, of
`heldout`, and `nearest_min` is its least value. The splits of the seeds 0, 1 and 2 train on
4611, 4614 and 4613 equations with a nonzero numerator and on 45, 42 and 43 with numerator
zero, so every held-out equation has anchors to try.

The nine checkpoints that answer every equation:

| Cohort | Seed | Update | Held out, nonzero numerator | With an anchor | Least margin less `2 ε` | Held out, numerator zero | With an anchor | Least margin less `2 ε` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adamw` | 0 | 30 000 | 4605 | 4605 | 3.30 | 51 | 51 | 6.42 |
| `adamw` | 0 | 40 000 | 4605 | 4605 | 3.14 | 51 | 51 | 4.17 |
| `adamw` | 2 | 20 000 | 4603 | 4600 | −0.30 | 53 | 53 | 4.55 |
| `adamw` | 2 | 30 000 | 4603 | 4589 | −0.75 | 53 | 53 | 4.84 |
| `adamw --answer-only` | 0 | 10 000 | 4605 | 4604 | −0.38 | 51 | 51 | 4.24 |
| `adamw --answer-only` | 1 | 20 000 | 4602 | 4602 | 1.71 | 54 | 54 | 4.31 |
| `adamw --answer-only` | 1 | 40 000 | 4602 | 4548 | −1.91 | 54 | 54 | 1.75 |
| `adamw --answer-only` | 1 | 50 000 | 4602 | 4602 | 1.61 | 54 | 54 | 2.98 |
| `adamw --answer-only` | 1 | 60 000 | 4602 | 4602 | 0.31 | 54 | 54 | 4.67 |

- At five of the nine every held-out equation has an anchor. There all 4656 held-out answers
  follow from training answers and distances between rows of scores, with 0.31 to 3.30 to
  spare. This is the premise of the theorem, measured on the scores that the model in doubles
  computes.
- At the other four, 1, 3, 14 and 54 held-out equations with a nonzero numerator have no
  anchor and are answered all the same. The condition is sufficient and not necessary.
- None of the other 108 checkpoints has an anchor for every held-out equation, as none can:
  each has a wrong held-out answer. Under AdamW, 1 to 4572 of their held-out equations with a
  nonzero numerator have one, and those with numerator zero all have one at 47 of the 51.
- Under Adam without weight decay the condition describes nothing. Seed 1 ends with 9 wrong
  held-out answers of 4656, and at its last checkpoint 1844 of its 4602 held-out equations
  with a nonzero numerator have an anchor; the least value is −135.8, the margins of its
  training equations with a nonzero numerator are 17.4 to 254.9, and the median error of a
  row of that orbit against the best single anchor is 141.8. Seeds 0 and 2 never have more
  than 1 and 19 such equations, and no checkpoint of the three runs has an anchor for every
  held-out equation with numerator zero.
- Both tests are repeated without rounding. `certified_exact` and `nearest_exact` read every
  score as the rational that the bits of the double say and compare the anchor's margin with
  the range of the differences in integers. They agree with the doubles at all 117
  checkpoints: `certified_exact` is true where the anchor's margin less `2 ε` is positive,
  at no checkpoint on the orbit of nonzero numerators and at 10 on that of numerator zero,
  and `nearest_exact` equals `nearest_certified` everywhere.
- What is exact in this section is the comparison of the computed scores. The forward pass
  that computes them rounds. The next section encloses the real-valued logits of the Lean
  decoder at the same parameters and repeats the test on the ends of the enclosures.

### Enclosures bound the rounding of the forward pass

Exploratory: computed on the retained checkpoints on 2026-11-12, after the two measurements
above and because their scores are those of a forward pass that rounds; no part of the
protocol.

The model in doubles is not the decoder of the Lean development. It rounds every operation, it
takes the sinusoids of the positions rounded to `f32`, as the source does, and the floor of its
variance is the double `1e-5`. The decoder of `src/Transformer/Grokking/Protocol/Model.lean`
is a function of real parameters, with the sinusoids of the reals and the floor `1/10⁵`. A
checkpoint's parameters are `f32` numbers and so are reals exactly. For each of the 239 logits
at `=` of that decoder on each of the 9312 equations, `quotient --enclose` computes two doubles
that the logit lies between (`src/enclosure.rs`):

- The pass is computed on intervals of doubles. A sum, a difference, a product, a quotient and
  a square root of doubles are rounded to a nearest double, so the real result is within half a
  gap of the computed one, and each end is then moved outward to the next double. The
  exponential, the sine and the cosine are sums of their series with a bound of the remainder
  added, and `10000^(i/128)` is a power of a repeated square root of 10.
- Such an interval is as wide as the rounding of a double times what the layers can make of an
  error. A row that is wider than `10⁻³`, or that does not decide its answer, is computed again
  in an arithmetic of about a hundred bits: a double and an interval for what the double drops,
  where the error of a sum or of a product of two doubles is a double that is computed exactly.
  The two enclosures of such a row hold the same logits, so they must have a real in common in
  every token, or the tool stops.
- An operation stops the tool rather than return what is not a set of reals, and a pass begins
  by checking that its thread rounds to nearest and does not flush subnormal numbers to zero.

That the two doubles enclose the logit is an argument about `src/enclosure.rs` and the
processor's arithmetic, and Lean does not check it. The tests hold the pass to the Lean
development: at the parameters `solver` it returns, in both arithmetics, a number from `1/900`
to `1/870` at the answer and 0 at the other 238 tokens, which is what `answerLogits_solver` and
`solverScale_mem` prove; and on random parameters the two arithmetics have a real in common in
every logit.

What the ends decide is proved in Lean, for any logits and any two rows that enclose them
(`src/Transformer/Grokking/Protocol/Enclosure.lean`). An answer whose lower end is above every
other upper end is the prediction (`predict_eq_of_enclosure`), and one whose upper end is below
another lower end is not (`predict_ne_of_enclosure`); answers all decided so give the accuracy
1 (`accuracy_eq_one_of_decided`). For the certificate, the lower end of the anchor's answer
less the largest other upper end is a lower bound of its margin, the differences of the two
rows lie between the least lower end less upper end and the largest upper end less lower end,
and if the bound exceeds the distance of those two numbers the premise of
`heldout_accuracy_eq_one_of_training_anchors` holds for the real logits
(`enclosure_gives_certificate`, `heldout_accuracy_eq_one_of_enclosed_anchors`). `quotient`
makes that test with the anchor that the section above chose, every step rounded against the
claim.
All 117 checkpoints, with the tool built from this revision. A width is the largest distance
between the two doubles of a logit at a checkpoint:

| Cohort | Checkpoints | Width in doubles alone | Held-out answers that doubles alone leave open | Rows computed again | Width of the result | Answers left open |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `adamw` | 30 | 6.5·10⁻⁸ to 5.5·10⁻⁵ | 0 | 0 | 6.5·10⁻⁸ to 5.5·10⁻⁵ | 0 |
| `adamw --answer-only` | 30 | 5.6·10⁻⁷ to 7.1·10⁻⁵ | 0 | 0 | 5.6·10⁻⁷ to 7.1·10⁻⁵ | 0 |
| `adam --flush-from 100000` | 57 | 1.2 to 93 | 709, at most 79 at one checkpoint | 9312 at each | 1.4·10⁻¹² to 5.5·10⁻¹² | 0 |

- Every answer of the decoder in exact reals is decided at all 117 checkpoints, and the
  numbers of wrong training and wrong held-out answers are those of the model in doubles at
  each of them. The counts of the sections above are therefore counts of the Lean decoder at
  the checkpoints' parameters, as far as `src/enclosure.rs` is right.
- At the nine checkpoints that answer every equation, the ends alone give the decoder in
  exact reals the held-out accuracy 1 (`accuracy_eq_one_of_decided`), with least margins of
  at least 0.36.
- The test of the certificate on the ends passes for every held-out equation at the same five
  checkpoints, with 0.312726 to spare at the least (`adamw --answer-only`, seed 1, update
  60 000; 0.312742 on the scores in doubles). At each of the 117 checkpoints the number of
  held-out equations that pass it is `nearest_certified`, in both orbits. So at those five
  the held-out answers of the real-valued decoder follow from its training answers and the
  structure of its logits (`heldout_accuracy_eq_one_of_enclosed_anchors`), and at the other
  four they do not follow that way, as on the scores in doubles.
- The model in doubles is close: over the 117 checkpoints the least lower bound of a margin
  is within 4.2·10⁻⁵ of the least margin in doubles, and the least excess within 1.3·10⁻⁴.
- Without weight decay intervals of doubles do not suffice. They are 1.2 to 93 wide and leave
  709 held-out answers open, 79 of them at seed 0, update 900 000; every row is computed
  again, to 5.5·10⁻¹² at the widest, and none stays open. The width of an interval is a bound
  and not an error: there too the least margin in doubles is within 4.2·10⁻⁵ of its bound.
- With `--enclose=0` at `adamw --answer-only`, seed 1, update 60 000, every row is computed in
  both arithmetics. All 9312 · 239 pairs of enclosures have a real in common, the wider
  arithmetic is 3.6·10⁻¹⁵ wide, and the least excesses are 0.312741 and 4.673801.
- This bounds the rounding of one forward pass at given parameters. The parameters are those
  that the trainer reached in `f32`; nothing here relates that trajectory to the one that the
  Lean optimizer would make in exact reals, and nothing is said of an update after the last
  checkpoint.

### The arithmetic decides the late trajectory

- Single precision changes the loss (Amendment 1). Once the probabilities of the other
  classes sum to less than half a unit in the last place of 1, PyTorch's `f32` loss is 0 and
  the target's entry of its gradient is exactly 0. The first launch computed the softmax in
  doubles and was stopped at 14 000 updates (`adam`: training accuracy 1, held-out 0.017 to
  0.018) and 8000 (`adamw`); it belongs to no cohort, and the cohort `adam`, loss in doubles,
  was not run.
- Subnormal numbers slow the `adam` runs sevenfold (Amendment 2): 1000 updates take 43 s
  before update 70 000 and more than 300 s at update 100 000, when 18 048 entries of each
  Adam moment are subnormal. Flushing them to zero restores 31 s.
- The flush is not neutral. From the same checkpoint of update 100 000, the run with gradual
  underflow and the run with the flush differ at the first update in 31 entries of the
  gradient of the readout, by at most one unit in the last place, through a rounding tie,
  and 1000 updates later in their record. Side by side, held-out errors of 4656:

  | Update | Seed 0, gradual | Seed 0, flushed | Seed 1, gradual | Seed 1, flushed |
  | ---: | ---: | ---: | ---: | ---: |
  | 100 000 | 4510 | 4510 | 4134 | 4134 |
  | 101 000 | 4490 | 4482 | 4173 | 4128 |
  | 110 000 | 4494 | 4486 | 4098 | 4037 |
  | 114 000 | 4518 | 4483 | 4060 | 3995 |
  | 131 000 | | 4468 | 3915 | 3861 |

  The two arithmetics give different runs of the same slow rise. A seed's late trajectory
  under `adam` is a property of the last bit of the arithmetic, not of the recipe and the
  seed alone.

### What the runs do not show

- The trainer was not compared with a PyTorch run. The author's code was read, never
  executed, and the random streams are not PyTorch's. The loss of accuracy under AdamW may be
  the recipe's or an error of this transcription; the tests hold the optimizer to its
  recurrence written out in doubles and the model to finite differences, not to the source's
  outputs.
- Three seeds, one machine, `f32`, a finite horizon. Seeds 1 and 2 have splits that the
  source never draws (deviation D1).
- A first crossing of 99% is not convergence: under AdamW every run crosses it and none
  keeps it. Under Adam one seed of three keeps 99% for its last 215 000 updates, and it never
  has every held-out answer right. No run here supports a claim that held-out accuracy tends
  to 1.
