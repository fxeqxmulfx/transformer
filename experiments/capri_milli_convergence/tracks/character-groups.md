# Can several characters resolve the four-way ambiguity?

The [four-answer experiment](four-answers.md) found a repeated error pattern. Character 4
cannot separate the four quotients 1, 22, 96 and 75. Adding character 44 still leaves all
four. Adding character 11 separates them. Does the number left over improve an early
prediction of the time to generalize addition?

## Measurement and comparison fixed before reading the combined features

The outcomes and leading-character results on seeds 200–202 have already been examined.
The first three seeds are exploratory. Reserve seed 203 for a separate test. Use the five
renamings in [composition](composition.md) in each seed. The original naming was outside
the five-task prediction and remains outside this comparison.

Use the same weighted character powers as in the four-answer experiment. The measurement
at the denominator includes 384 units from the first three blocks. Count a character and its
conjugate once. Order them by decreasing power, breaking exact ties by smaller index.
Use two primary definitions of active characters.

* Take the three strongest pairs with positive power.
* Take every pair holding at least 5% of the power, including ties at the boundary.

Use the first pair alone as the previous baseline, and two, four, 2% and 10% as sensitivity
checks. Always report how often a threshold selects nothing. This leaves every quotient
possible under that selection rule and says nothing about information in discarded units.

### What is counted?

Write a nonzero quotient as 5 raised to an exponent modulo 96. A character of index k makes
k turns over the 96 exponents. Two exponents differing by t have the same phase exactly
when 96 divides kt. For several indices let d be their greatest common divisor together
with 96. The simultaneous conditions are equivalent to 96 dividing dt. In one direction
each index is a multiple of d. In the other direction Bézout's identity writes d as an
integer combination of the indices and 96. Thus the valid differences are the d multiples
of 96/d modulo 96. In the empty case d is 96.

For a uniform nonzero quotient and exact observations of all selected complex phases, each
observation leaves d equiprobable choices. Their entropy is d × (1/d) × ln d = ln d nats.
This calculation idealizes what the units represent. A real unit can mix several components,
the network may have access to only one projection of a phase, and small components can be
noisy. The statistic is a property of the selected indices. It does not measure the conditional
entropy given the network's full state.

### Prediction

At update 10,000 use every run that has yet to reach 90% on the hidden-addition sample.
Repeat at 30,000, excluding all earlier and simultaneous crossings. Also report a matched
30,000 comparison restricted to shuffles of 48, 72 and 96. Score remaining updates until
the first 90% or 120,000 updates, whichever comes first. Mark runs still below the criterion
through 120,000 as censored. The cap makes their restricted time observable.

Fit an intercept and task entropy H by ordinary least squares. In separate fits add one
predictor ln d with its own coefficient. If the added predictor provides no independent
variation in the training fold, use H alone. Clip each prediction to the remaining window.
Compare with the training mean and the mean in the same shuffle size across the training
seeds, falling back to the training mean when the task is absent. Leave one entire seed out
at a time. Report mean absolute error in updates across predictions, keeping folds visible.
For seed 203 train on all three development seeds. At 10,000 test separately whether each
primary definition beats both entropy alone and the single-character predictor. Keep all
results, even if a sensitivity check looks better.

### Read the weights

From `experiments/capri_milli_mixed` run the following in Bash. The additional snapshots of
shuffles 48 and 72 track the change around the previously selected plateaus.

```sh
package=../capri_milli_convergence/units_and_waves
export RUSTFLAGS="-C target-cpu=native"
cargo test --locked --release --manifest-path "$package/Cargo.toml"
cargo build --locked --release --manifest-path "$package/Cargo.toml"
reader="$package/target/release/units-and-waves"
location=runs/why/composition
output="$location/character-groups"
mkdir -p "$output"
for seed in 200 201 202; do
    "$reader" ambiguity "$location/seed-$seed"/shuffle-*/weights-{10000,30000}.f32 \
        "$location/seed-$seed"/shuffle-{48,72}/weights-{20000,40000,50000,60000,70000,80000}.f32 \
        > "$output/seed-$seed.tsv" || exit 1
done
```

Columns 2–5 are indices, 6–9 are normalized shares, 10–13 are successive multiplicities.
Columns 14–19 give retained count and multiplicity at each threshold. Later versions append
three [quartet powers](quartet-power.md) that play no role in this comparison. The tests check
all 48 × 48 index pairs by counting matching phases directly.

## Did a second or third character help?

At update 10,000 on seed 200, shuffle 72 had leading indices 30, 15 and 44. The first
leaves six possibilities since gcd(96, 30) = 6. Including 15 leaves gcd(6, 15) = 3,
then including 44 leaves gcd(3, 44) = 1. Shuffle 48
already had one possibility with index 31 alone. Combining three characters erased the
difference. The same thing happened on the other two seeds.

| Seed | Leading multiplicity, 48 vs 72 | Joint multiplicity of three, 48 vs 72 | Observed delay of 48 | Predicted with one | Predicted with three |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 1 vs 6 | 1 vs 1 | 31,000 | 18,729 | −6,981 |
| 201 | 1 vs 3 | 1 vs 1 | 42,250 | 3,236 | −6,634 |
| 202 | 1 vs 12 | 1 vs 1 | 30,500 | 24,231 | −5,691 |

Each delay is the first crossing for shuffle 48 minus that for 72, in updates. For example,
83,500 − 52,500 = 31,000 on seed 200. Both predictions fit entropy and log multiplicity
separately on the other two seeds. The leading character got the order right all three times,
with **larger** multiplicity on the **faster** task. That sign runs against a simple penalty
for each unresolved choice. This paired comparison is exploratory.

### How well did the times transfer across seeds?

These are the comparisons specified in `4bbb6b684`. Each cell is the sum of absolute
prediction errors divided by the number of eligible runs in that column, rounded to the
nearest update. Every run reached at least 14,746 correct out of 16,384 by 120,000
(0.9 × 16,384 = 14,745.6). At 30,000 all three unshuffled logarithms and two shuffles of 24
had already crossed. The matched column drops the remaining shuffle of 24 (seed 202)
from both fitting and scoring.

| Predictor | 10,000 (15 runs) | 30,000 (10 runs) | 30,000 matched (9 runs) |
| --- | ---: | ---: | ---: |
| Training mean | 26,273 | 19,275 | 18,981 |
| Mean at the same shuffle size | 12,117 | 13,721 | 12,694 |
| Task entropy alone | 17,469 | 25,550 | 17,929 |
| Entropy and log multiplicity of one | 14,669 | 26,239 | 19,097 |
| Two | 14,857 | 33,593 | 28,304 |
| **Three** | **17,546** | **30,874** | **28,792** |
| Four | 17,546 | 32,237 | 23,995 |
| At least 2% | 17,564 | 30,874 | 28,792 |
| **At least 5%** | **15,797** | **33,593** | **28,304** |
| At least 10% | 17,564 | 28,961 | 22,725 |

From the row for one character down, only the rule for selecting characters changes.
How much variation survives the selection? At 10,000 the three strongest left one choice
in 13 of 15 runs. The exceptions were seed 200 with zero shuffled names (three choices)
and seed 201 with 24 (two choices). The 5% rule selected zero characters in 12 runs and
one in the other three. Its early error therefore says nothing about combining two signals.
For 2%, 5% and 10%, respectively, the numbers of empty selections were 0, 12 and 14 at
10,000, then 0, 0 and 1 in each comparison at 30,000.

| Seed left out at 10,000 | Entropy | One | Three | At least 5% |
| --- | ---: | ---: | ---: | ---: |
| 200 | 16,633 | 16,246 | 17,919 | 15,559 |
| 201 | 18,913 | 16,070 | 18,978 | 17,571 |
| 202 | 16,862 | 11,690 | 15,740 | 14,261 |

The single-character advantage over entropy disappears at 30,000. Averaging times at
the same shuffle size did better in all three aggregate comparisons. This baseline needs
training data at the shuffle size of interest. The five runs within a seed share an
initialization and split in name coordinates, and the training folds overlap. Three seeds give little evidence
about the size or stability of any advantage.

As a separate check, forcing equal weights by fitting one slope on H + ln d at 10,000
gave errors of 25,369 (one), 19,993 (three) and 18,237 (5%). These rows and the signed
delays above are additional diagnostics outside the primary comparison.

## When do the four answers disappear?

What if joint multiplicity tells us which mistakes to expect right now? On seed 200 at
40,000 with 48 shuffled names, indices 4, 38 and 1 held 21.1%, 14.7% and 10.0% of the
measured power. The third index would distinguish all 96 quotients on its own. Yet on
12,542 / 16,384 ordinary triples the network still gave the four highest scores to the
four group members, with only 4,053 correct winners.

For an exploratory count, use both shuffles, three seeds and eight checkpoints per run.
Call a checkpoint positive if the exact four answers occupy the top four places on more
than 40% of ordinary triples, at least 6,554 of 16,384. Compare that with d equal to
exactly four. Seven of the 48 checkpoints were positive.

| Rule | Positive and d = 4 | Positive and d ≠ 4 | Other and d = 4 | Other and d ≠ 4 |
| --- | ---: | ---: | ---: | ---: |
| Leading character | 7 | 0 | 9 | 32 |
| Three strongest | 5 | 2 | 3 | 38 |
| At least 5% | 5 | 2 | 2 | 39 |

Both multi-character rules missed seed 200 at 40,000 and seed 201 at 70,000. The latter
still had 8,059 exact sets even though its three strongest indices 4, 2 and 8 left only
two choices. These are repeated observations of six trajectories. They show why it matters
whether the output actually uses a distinction present in the spectrum. The
[memory swaps](four-answers.md) test where that information reaches the output.

## Reproduce the comparisons

Continue in the same shell after reading the weights. The last two columns give mean
absolute error and predicted delay of shuffle 48 relative to 72. A dash denotes an
unavailable comparison. The rows starting with `sum_` impose equal weights.

```sh
source=../capri_milli_convergence/character_prediction.rs
rustc --edition 2024 -Dwarnings --test "$source" -o "$output/prediction_tests"
"$output/prediction_tests"
rustc --edition 2024 -Dwarnings "$source" -o "$output/predict"
"$output/predict" "$location" > "$output/development.tsv"
awk '$4 == "all" || $1 == 10000' "$output/development.tsv"
```

To reproduce the last table, also generate the [ordinary answer traces](four-answers.md#reproduction).
The first two columns below indicate a positive checkpoint and d = 4. The remaining three
give counts for one character, three and the 5% rule in that order.

```sh
location=runs/why/composition
output="$location/character-groups"
awk -F '\t' '
    $4 == "ordinary" {
        key = "seed-" $1 "/" $2 "/weights-" $3 ".f32"
        total[key] += $6
        leaders[key] += $13
        next
    }
    $1 ~ /\/shuffle-(48|72)\// {
        key = $1
        sub(/^.*\/seed-/, "seed-", key)
        if (total[key] != 16384 || seen[key]++) exit 1
        frequent = (5 * leaders[key] > 2 * total[key])
        leading[frequent, $10 == 4]++
        three[frequent, $12 == 4]++
        threshold[frequent, $17 == 4]++
        count++
    }
    END {
        if (count != 48) exit 1
        for (frequent = 1; frequent >= 0; frequent--)
            for (four = 1; four >= 0; four--)
                print frequent, four, leading[frequent,four]+0, three[frequent,four]+0, threshold[frequent,four]+0
    }
' "$location"/transition/seed-20{0,1,2}-shuffle-{48,72}.tsv "$output"/seed-20{0,1,2}.tsv
```

### Reserved seed

Run this once the five shuffles reach 120,000, or append `--wait` to wait for their
checkpoints. The resulting `reserved.tsv` scores only seed 203. Compare the errors of
`three` and `minimum_5` separately with both `entropy` and `one` at 10,000.

```sh
reader=../capri_milli_convergence/units_and_waves/target/release/units-and-waves
./check_character_groups.sh "$location" "$reader" "$output/predict"
```
