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

## Frequency selection and phase compensation, design before interventions

For the frequency experiment, use the original split on seeds 200–203. Change only the initialization
of the tied embedding. Draw four distinct frequency pairs uniformly from the squares for one arm and
two squares with two nonsquares for the other, sharing the first two squares. Add an orthogonal sine
and cosine signal in a different pair of embedding coordinates per frequency, rescaling the total
embedding back to its original norm. Target a perturbation with the same Euclidean norm as the original
embedding before rescaling. For the reverse direction, use character 24 with a perturbation one third
of the original norm, and the identical perturbation permuted across nonzero residues. Each signal has
mean zero. The two directions have separate controls. Neither changes optimizer state during training.

At 40,000 updates measure both the intervention's persistence and the response. Count all seeds,
including incomplete learners. Use the [units-and-waves](units-and-waves.md) definition of the clock,
the first three feed-forward layers at the denominator, and each unit's contribution to the variance
of its write. For squares against mixed, predict higher power in the implanted clock frequencies
than 4/48 in at least six of eight runs and larger excess of the Legendre pairing over parity-matched
random pairings in at least three of four comparisons. In the reverse direction, character 24 squared
is the Legendre symbol. Predict a larger absolute imbalance of the clock power on squares and
nonsquares in the true arm than in the permuted arm for at least three seeds. Check whether the
character actually gains power at the denominator. This tests the effect of planting one signal in a
shared input and output table. One cannot infer a direct causal link between internal layers from it.

For a separate test of transmission, use the two available original full-schedule checkpoints of
[remove-waves](../../capri_milli_remove_waves/README.md), seeds 3 and 4. Fit the state means at every
quotient on 24 random denominators and all shifts. Test on eight other denominators per nonzero
quotient and all shifts, using seed 2026 for the single ordering. At the end of block 3, turn the
characters holding 99% of the joint quotient dependence at the denominator and shift positions
(keep the shift index). Substitute twice the quotient and, separately, five times the quotient.
At the shift position after attention 4, before the final feed-forward, estimate the additive waves
holding 90% of the clean quotient mean averaged over shifts. Predict the difference of those waves
evaluated at the new and old quotients. Subtract this predicted difference at that position.
Also subtract it alone, and use an equal-energy control permuted over nonzero quotients.

In all four cases predict that at least 90% of answers will move as specified and at least 80%
will return to the original answer after compensation, compared with less than 20% for permuted
compensation. Compare the actual and predicted changes of the downstream mean using cosine similarity
and squared residual divided by squared actual change. The first two seeds have previously shown a
response to phase shifts. This test of compensation uses familiar models and new interventions.

## Reproducing the frequency comparison

From `experiments/capri_milli_mixed`, build the trainer and the independent processor reader.
The four conditions, `squares`, `mixed`, `character` and `permuted`, use the original quotient labels.
The reader computes the clock from all triples in FP32. It weights unit shares by their contribution to
the variance and compares the Legendre pairing with 1,000 random pairings preserving parity. The reported
imbalance is the absolute difference between the proportions of clock power in the two square classes.
A high proportion on an implanted set can occur even when the total clock signal is small. Inspect the
full test scores too. The table is tied, and either input or output changes may influence the result.

```sh
cargo build --locked --release
RUSTFLAGS="-C target-cpu=native" cargo build --locked --release --manifest-path ../capri_milli_convergence/units_and_waves/Cargo.toml
./selection.sh
```

Each directory in `runs/why/selection/seed-*/` keeps the treatment frequencies, samples, full evaluation at
40,000 steps and `selection.tsv`. The frequency file in the permuted arm describes the signal before
permutation. The reader leaves the implanted-wave column empty of a numerical value in both character arms.

## Can a later intervention undo the change to the quotient?

On both original checkpoints, every one of the 74,496 test triples (96 nonzero quotients × 8
denominators × 97 shifts) started correct. Turning the characters left zero original answers.
The predicted additive correction then restored every answer. Shuffling that correction across
quotients with the same total squared length restored only 776 to 890. Applying the correction
on its own left every answer correct.

| Seed | Multiply by | Moved to predicted answer | Cosine | Relative squared error | Restored | Permuted control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2 | 74,496 | 0.935 | 0.128 | 74,496 | 786 |
| 3 | 5 | 74,496 | 0.945 | 0.107 | 74,496 | 776 |
| 4 | 2 | 74,494 | 0.941 | 0.123 | 74,496 | 776 |
| 4 | 5 | 74,496 | 0.947 | 0.102 | 74,496 | 890 |

For each quotient x and multiplier u we predicted the state change as the clean wave projection
at ux minus the same projection at x. For frequency j this advances its phase by
2πj(u − 1)x/97. We measured the actual change on disjoint denominators and averaged over shifts,
then compared the concatenated vectors across all quotients. The cosine measures alignment.
The relative squared error divides the squared norm of the prediction error by the squared norm
of the actual change. The mean change can be predicted to within 10.2–12.8% by this measure.

All three preregistered answer thresholds held. The intervention used 34 and 40 character pairs
(counting the real character once) in seeds 3 and 4, and 40 and 29 additive pairs. These are broad
projections. The correction is supplied with the quotient and can inject information. This experiment
identifies a predictable response to the early intervention. It leaves open how many waves suffice,
whether another basis works equally well, and which operations mediate the response. The two multipliers
reuse the same test examples and the two checkpoints were selected for known phase responses.

Run the FP32 processor experiment from `experiments/capri_milli_mixed` after the release build above.
Use the final `weights-441047.f32` and `shape.txt` of the original transition runs.

```sh
for seed in 3 4; do
    target/release/capri-milli-mixed why basis-change compensate "runs/transition/s$seed" 441047
done
```

## Follow-up questions after the first results

At 40,000 updates the first shuffle of 24 labels had 40,299/43,680 on hidden additions but only
11,769/44,160 on hidden divisions. If the model computes the original logarithm and fails to
rename some labels, the error on changed names should often be the unpermuted answer. Count it
separately from all other wrong guesses. This check is exploratory. Use all the retained snapshots
at 40,000 for seed 200.

The phase compensation results used most frequencies. As a stronger test on the same two seeds,
keep the early intervention fixed and compare downstream corrections from the eight leading
additive pairs, the eight leading character pairs, and a permuted additive correction. Compare
the raw energies too. Predict more than 75% restored with eight waves and under 25% with eight
characters in all four cases. These thresholds were chosen after the broad projection results.

### Eight frequencies are enough to restore most answers

Hold the intervention at block 3 fixed. Choose the eight leading frequencies of each basis by the
clean mean state at the shift position after attention 4. For either projected function P, subtract
P(ux) − P(x). The extra rescaling control multiplies the character correction by the square root
of the wave energy divided by the character energy. Energy here sums squared corrections over
quotients and channels before broadcasting to all shifts.

| Seed | Factor | Waves restored | Characters restored | Shuffled wave correction | Wave energy | Character energy | Characters at matched energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2 | 69,239 | 0 | 776 | 106.78 | 146.53 | 0 |
| 3 | 5 | 73,198 | 4 | 837 | 107.12 | 211.06 | 0 |
| 4 | 2 | 74,496 | 0 | 794 | 72.67 | 6.08 | 158 |
| 4 | 5 | 74,496 | 157 | 1,161 | 74.47 | 36.37 | 4,001 |

All counts are out of 74,496. All four comparisons passed both thresholds. Even when the character
correction was larger, it restored at most four answers on seed 3. The difference persists after
matching energy. This is evidence that a small set of additive frequencies carries a usable effect
of the early intervention at this particular position. The experiment does not establish a minimum
size or identify an individual attention head. The test uses the original quotient to compute the
correction in both bases.

```sh
for seed in 3 4; do
    target/release/capri-milli-mixed why basis-change compensate "runs/transition/s$seed" 441047 --sparse
done
```

## Reading a completed checkpoint

From `experiments/capri_milli_mixed`, the following commands read the 40,000-update comparison
and any completed endpoints. The report first uses all triples in each cell for accuracy, in
percent. The last four columns are the first sampled 90% crossings, in updates. A missing crossing
ranks last, tied with other censored observations. If every time ties, the correlation is undefined.
An unfinished task has no row. The diagnostic replays the saved weights and verifies the correct
counts against the full evaluation before reporting the two subsets of each group.

```sh
root=runs/why/composition
rustc --edition 2024 ../capri_milli_convergence/composition_report.rs -o "$root/report"
"$root/report" "$root" 40000
"$root/report" "$root" 441047
for task in original shuffle-0 shuffle-24 shuffle-48 shuffle-72 shuffle-96; do
    target/release/capri-milli-mixed why composition diagnose "$root/seed-200/$task" 200 "$task" 40000
done
```

## First paired comparison at 40,000 updates

On seed 200 the unshuffled logarithm answered 2,386 of the 2,400 double holdouts correctly.
The original task answered three. Shuffling a subset of 24 names produced a third pattern.
The network answered most new additions but missed most new divisions.

| Task | Entropy (nats) | Ordinary (%) | Hidden division (%) | Hidden addition (%) | Both correct / 2,400 | First 90% on hidden addition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 4.5545 | 95.468 | 84.529 | 0.128 | 3 | >40,000 |
| Logarithm | 0.8439 | 99.718 | 99.735 | 99.446 | 2,386 | 11,250 |
| Shuffle 24 | 2.8060 | 97.529 | 26.651 | 92.260 | 542 | 21,750 |
| Shuffle 48 | 3.7454 | 24.920 | 25.245 | 0.000 | 0 | >40,000 |
| Shuffle 72 | 4.0957 | 95.304 | 93.182 | 0.174 | 2 | >40,000 |
| Shuffle 96 | 4.1316 | 98.775 | 73.689 | 0.250 | 5 | >40,000 |

All six full evaluations used 357,281 ordinary examples, 44,160 hidden divisions with seen
additions and 43,680 hidden additions with seen divisions. The 4,111 held-out zero numerators
are separate. Shuffling a subset can leave fixed points. For example, 71 names changed in
the shuffle of 72. For the five logarithmic permutations, the rank correlation of entropy with
the first sampled 90% on hidden additions is 0.8944 with three times tied at the censoring limit.
One seed and two observed crossings cannot distinguish a smooth trend from a change between
learning strategies. The accuracy at a fixed update need not increase with concentration.

**Does the old logarithmic answer explain the mistakes?** In the shuffle of 24, all 24 selected
names moved. Among the 11,040 division-only tests of changed names, 298 were right, versus
11,471 of 33,120 with unchanged names. Of the 11,040 − 298 = 10,742 mistakes on changed names,
3,567 (33.2%) matched the answer before permutation. On the double holdouts with changed names
the corresponding count was 179 of 590 mistakes. With 48, 72 and 96 selected names, the old
answer accounts for 101 of 16,625, 71 of 2,188 and 5 of 11,619 division-only mistakes. The old
answer explains part of the effect at 24. Even for unchanged names the model missed most unseen
divisions there. Replaying the saved weights reproduced all 24 full held-out counts in the table.

### What happened when the original task had more time?

On the same seed, the first sampled 90% on unseen divisions came at update 47,750
(14,846/16,384) and on unseen additions at 112,250 (14,901/16,384). The intersection
crossed at 115,000 (2,168/2,400), compared with 11,250 (2,348/2,400) for the logarithm.
At 120,000 the original task had 2,372/2,400. The large early difference therefore includes
a delay in learning. A first crossing need not persist. The endpoint predictions concern
441,047 updates and the specified independent seeds.

```sh
for task in original shuffle-0; do
    echo "$task"
    awk 'NR > 1 && $1 <= 120000 {
        for (column = 8; column <= 14; column += 3)
            if (10 * $column >= 9 * $(column + 1) && !seen[column]++)
                print $1, column, $column, $(column + 1)
        if ($1 == 120000) print $1, "both", $14, $15
    }' "runs/why/composition/seed-200/$task/samples.tsv"
done
```

### First full schedule on the original task

Seed 200 got all 2,400 double holdouts right at 441,047. It missed one ordinary example and one
addition with a familiar division. Every division-only example, every zero numerator and every
training example was correct. The two mistakes give 903,262/903,264 over the entire table in BF16.

| Test | Correct | Total |
| --- | ---: | ---: |
| Training | 451,632 | 451,632 |
| Ordinary | 357,280 | 357,281 |
| Hidden division | 44,160 | 44,160 |
| Hidden addition | 43,679 | 43,680 |
| Both hidden | 2,400 | 2,400 |
| Held-out zero | 4,111 | 4,111 |

Read the counts with `cat runs/why/composition/seed-200/original/full-441047.tsv` in
`experiments/capri_milli_mixed`. From 144,000 through 300,000 all 625 evaluations of the
intersection reached at least 99%, including 45 perfect scores. That interval was selected
after looking at the curve. These repeated observations count as one seed for the prediction.

```sh
awk 'NR > 1 && $1 >= 144000 && $1 <= 300000 {
    count++
    passed += (100 * $14 >= 99 * $15)
    perfect += ($14 == $15)
} END { print count, passed, perfect }' runs/why/composition/seed-200/original/samples.tsv
```

### Does the entropy ordering survive a different definition of the crossing?

Figure 7 of the two-bases article uses the first five seed-200 variants with 120,000 updates
available. Each has 480 observations of all 2,400 double holdouts. The first time at least 2,160
answers are correct gives one measure. For a second, take the first check after the last miss
of that threshold through update 120,000. This common window and the second measure were
chosen after observing the curves.

| Naming | Mean entropy in nats | First 90% | Correct then | At least 90% from here through 120,000 |
| --- | ---: | ---: | ---: | ---: |
| Logarithm | 0.8439 | 11,250 | 2,348 | 29,500 |
| Shuffle 24 | 2.8060 | 84,500 | 2,163 | 84,500 |
| Shuffle 48 | 3.7454 | 88,250 | 2,199 | 88,250 |
| Shuffle 72 | 4.0957 | 52,500 | 2,183 | 52,500 |
| Original | 4.5545 | 115,000 | 2,168 | 115,000 |

The initial four runs, excluding the shuffle of 72, had strictly increasing first crossing times
in entropy order. The fifth run broke that ordering. In the order of the table the ranks of
the first crossing times are 1, 3, 4, 2, 5. The sum of squared differences from 1, 2, 3, 4, 5
is 0 + 1 + 1 + 4 + 0 = 6. Spearman’s correlation is 1 − 6 × 6 / (5 × 24) = 0.70.
At this comparison the shuffle of 96 had only 40,000 updates. Its crossing time is unknown.

The logarithmic run fell to 1,887 correct at 29,250 and recovered to 2,398 at 29,500.
The original-to-logarithm ratio
therefore falls from 115,000 / 11,250 ≈ 10.2 to 115,000 / 29,500 ≈ 3.9. These are paired tasks
on one seed. Prediction 2 above uses a different test group and the five logarithmic variants.

From `experiments/capri_milli_mixed` run the following to check the five points.

```sh
for task in shuffle-0 shuffle-24 shuffle-48 shuffle-72 original; do
    directory="runs/why/composition/seed-200/$task"
    echo "$task"
    grep '^geometry ' "$directory/settings.txt"
    awk 'NR > 1 && $1 <= 120000 {
        if ($1 != 250 * ++count || NF != 19 || $15 != 2400) exit 1
        if ($14 < 2160) last_below = $1
        else if (!first) { first = $1; correct = $14 }
    } END {
        if (count != 480 || !first || last_below == 120000) exit 1
        print first, correct, last_below + 250
    }' "$directory/samples.tsv" || exit 1
done
```

### How much do the five observed pairings matter?

Spearman's correlation stays at 0.70 under both crossing rules. It sees the ranks, so it
misses the move from 11,250 to 29,500. To keep the distances, we added this exploratory
comparison after observing the runs. It leaves the predictions above unchanged.

Give each observed point (entropy, time) mass 1/5. Call this distribution P. Independently
choosing one of the five entropies and one of the five times gives Q, with mass 1/25 on each
grid point. These 25 combinations reuse the five observations. For two points, divide the
entropy difference by the entropy width and the time difference by the time width. Square
both ratios and add to obtain the squared distance. The Gaussian similarity is the exponential
of minus half that sum.

For each distribution take the mean similarity over all ordered pairs, including self-pairs.
Add these two means, then subtract twice the mean similarity between P and Q. This is the
empirical squared [maximum mean discrepancy](https://jmlr.org/papers/v13/gretton12a.html)
(MMD²). Comparing the joint distribution to the product of its marginals this way gives
[HSIC with a product kernel](https://proceedings.mlr.press/v139/freidling21a/freidling21a-supp.pdf#page=2)
with the biased empirical normalization. The code expands the same sum with weights P − Q.
Reflecting every time around the center of the window leaves all distances unchanged and
reverses the Spearman sign. MMD² alone cannot give the direction.

On each axis take the median of the ten distances between distinct tasks, averaging the
middle two. The widths are 1.519078 nats and either 38,500 updates for first crossings or
33,875 for sustained ones. Multiply both by the factor in the first column. Reassign the five
times in all 5 × 4 × 3 × 2 × 1 = 120 orders at those fixed widths. Count scores at least as
large as observed, including the observed order and allowing 10⁻¹² for rounding.

| Width factor | First MMD² | At least as large | Sustained MMD² | At least as large |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.09213428 | 41/120 | 0.08732084 | 51/120 |
| 1 | 0.04866294 | 28/120 | 0.03942874 | 44/120 |
| 2 | 0.01251950 | 15/120 | 0.00972352 | 23/120 |

The observed pairing stands out more at larger widths. The task variants share a seed,
batches and nested subsets of names. We have no basis for treating the times as exchangeable
across these tasks. The counts describe this set of assignments. We draw no p-value or
causal inference from them. The 480 checks on a run locate its crossing and give one time.

From `experiments/capri_milli_mixed`, reproduce the comparison on this fixed set of five tasks.
The program stops if any time is censored or any scheduled check in the window is missing.

```sh
source_file=../capri_milli_convergence/composition_dependence.rs
rustc --edition 2024 --test "$source_file" -o runs/why/composition/dependence_tests
runs/why/composition/dependence_tests
rustc --edition 2024 "$source_file" -o runs/why/composition/dependence
runs/why/composition/dependence runs/why/composition/seed-200
```
