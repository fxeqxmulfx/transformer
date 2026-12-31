# Can Capri-Milli generalize both operations at once?

## Protocol fixed before training

For each nonzero quotient modulo 97, withhold five of the 96 denominators and independently five of the 97 shifts.
Keep every combination of those choices in the test set from the first update. This gives four disjoint tests.

| Division | Addition | Count before taking the training half |
| --- | --- | ---: |
| Seen | Seen | 96 × 91 × 92 = 803,712 |
| Hidden | Seen | 96 × 5 × 92 = 44,160 |
| Seen | Hidden | 96 × 91 × 5 = 43,680 |
| Hidden | Hidden | 96 × 5 × 5 = 2,400 |

Shuffle the first cell with the 9,312 zero-numerator triples and train on 451,632 examples. Score held-out
zero numerators separately. Verify every retained division and addition occurs in training. Use the four-block
SiLU recipe at rate and decay 0.01 with batches of 2,048 through update 441,047 including cooldown. Retain
both AdamW moments across restarts. Report correct counts and mean cross-entropy on all cells at the endpoint.
Use fixed samples of up to 16,384 per cell every 250 updates to date the first 90% crossings. The unit of
replication is the seed. A crossing outside the observation window is censored.

### Predictions

1. For the original task, at least 24 of seeds 200–231 will reach 99% on the intersection at the endpoint.
   In at least 20, division alone will cross 90% earlier than addition alone. Compare the two crossings even
   when the first test to pass is the intersection. Record ties and missing crossings.
2. For seeds 200–203 compare the original task with renamed quotients. Set the name of zero to zero and
   the name of each nonzero quotient to one plus its base-five discrete logarithm. Randomly permute a nested
   subset of 0, 24, 48, 72 or 96 of those 96 names. Generate splits in coordinates (name, denominator, shift),
   changing only the numerator to realize each name. Every minibatch then has identical shifts and targets.
   Expect the unshuffled logarithm to cross 90% on hidden additions sooner than the original in at least
   three pairs. Expect the average entropy of the character powers of a wave of the name to correlate
   positively with this time across the five permutations in at least three seeds. Rank censored times last
   and tied. Report the intersection separately. A rapid addition alone cannot establish both rules.
3. To distinguish frequency selection from a common cause, intervene on the shared embedding before training.
   Compare four additive frequencies chosen from quadratic residues with four split evenly across the two
   square classes. In the other direction compare the effect of adding a multiplicative character with that
   of an equal-energy shuffled copy. Measure the resulting frequencies in the trained network separately
   from the intervention. The prediction is that the square-only arm will favor mixtures of characters
   differing by the Legendre symbol more than the mixed arm. Details and thresholds must be set before
   this intervention.

The earlier [two roads](roads.md#which-half-is-by-rote) study withdrew divisions during training.
The [data-size](data-size.md) experiment removes the intersection from evaluation and can stop on addition
alone. These protocols have different denominators and stopping rules. No comparison of onset times between
them and this split isolates the effect of hiding divisions.

## Reproduction

From `experiments/capri_milli_mixed`, build and check the split on the processor. The geometry columns
give the seed, task, mean entropy in nats, mean largest squared coefficient and mean sum of fourth powers
of coefficient moduli. For each of the 48 positive additive frequencies, expand the wave of the name on
all 96 nonzero residues in the 96 multiplicative characters. Divide each inner product by 96.
The squared moduli sum to one. Average each statistic over the 48 conjugate pairs.

```sh
cargo build --release --locked
cargo test --release --locked --bin capri-milli-mixed why::composition
program=target/release/capri-milli-mixed
for seed in 200 201 202 203; do
    for task in original shuffle-0 shuffle-24 shuffle-48 shuffle-72 shuffle-96; do
        "$program" why composition geometry "$seed" "$task"
    done
done
```

On CUDA, check a restart against uninterrupted training. The binary writes its FP32 masters and both
moment vectors to a single checkpoint every 10,000 steps and at the requested stop. The separate
weight snapshots can be read without optimizer state. Each sample report gives correct count, number
of examples and mean loss for training and the five disjoint held-out groups. A full report scores
all 903,264 triples once.

```sh
mkdir -p runs/why
check=$(mktemp --directory runs/why/composition-check.XXXXXXXX)
"$program" why composition train "$check/straight" 199 original 500
"$program" why composition train "$check/resumed" 199 original 250
"$program" why composition train "$check/resumed" 199 original 500
for file in checkpoint.bin samples.tsv full-500.tsv; do
    cmp "$check/straight/$file" "$check/resumed/$file"
done
```

First score all six tasks on seed 200 at 40,000 updates. Continue through the full schedule for
the 32 original seeds and the 20 paired tasks serially with `./composition.sh`.
The optional arguments are the executable and output directory, which defaults to
`runs/why/composition`. Rerun the same command with the same binary to resume after an interruption.
A run that reaches a high score proceeds to the scheduled end. Each run uses about 80 MB of disk.

## Checks and input geometry

The GPU restart comparison on seed 199 gave byte-identical checkpoints, sample histories and all six full
scores after 500 updates. The split test checks all 903,264 triples for duplication, labels and pairing.
The training binary also verifies coverage of every evaluated pair on each run.

Before training, mean entropy over the 48 waves was 0.844 nats at zero shuffled names. Across seeds
200–203 it rose to 2.806–2.867 at 24, 3.745–3.795 at 48, 4.087–4.115 at 72 and 4.130–4.138 at 96.
The original task gave 4.554 nats. Each nonconstant wave has one power of 1/9,216 and 95 powers of
97/9,216 there. The original task is therefore more spread out by this measure than these four random
permutations. The endpoint comparison will test whether this ordering translates into learning time.
