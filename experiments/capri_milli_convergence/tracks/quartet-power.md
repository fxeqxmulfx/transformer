# Does the network put enough power into telling four answers apart?

On seed 200 at update 40,000 with 48 names shuffled, character 1 alone would separate
every quotient if we knew its exact phase. Yet the model put the four answers associated
with one group of quotients in the top four places on 12,542 of 16,384 ordinary triples.
What if the strength of the distinction matters more than its presence?

## Which characters distinguish which answers?

Start with quotient 1. Multiplying by 22 repeatedly gives 22, 96, 75 and then 1 again.
Since 22 is 5 raised to the power 24 modulo 97, a character of index k advances by
24k / 96 = k / 4 turns at each step. There are three cases.

| Index | Phases starting at 1 | What the phase can distinguish |
| --- | --- | --- |
| Multiple of four | 1, 1, 1, 1 | Only differences outside the quartet |
| Remainder two on division by four | 1, −1, 1, −1 | Two pairs, each containing opposite elements |
| Odd | 1, i, −1, −i or its conjugate | All four members |

For any starting quotient the same factors multiply its initial phase. For each of the
384 units in the [earlier measurement](character-groups.md), let f(q) be the mean
activation over the 96 denominators of nonzero quotient q. Replacing q by −q multiplies
character k by (−1) to the power k. Subtracting the two values and halving cancels
every even character and preserves every odd one. Thus **odd power** is the average
square of (f(q) − f(−q)) / 2 over the 96 quotients, weighted by the unit's squared
write strength as in `Unit::size`, then summed over units.

Likewise, averaging over the quartet preserves precisely the characters divisible by
four. The mean square deviation from this average gives **within-quartet power**,
the sum of the odd and remainder-two powers. Orthogonality makes these squared
averages equal to the corresponding sums of character powers. We check both identities
directly against the activations. Divide each by total nonconstant power to get a share.
These quantities describe the units at the denominator. The [memory swaps](four-answers.md)
show why their contributions to the output require a separate test.

## Comparisons fixed before computing the new powers

We have seen the outcomes, leading indices and some individual shares for seeds 200–202.
Use these seeds for exploration and reserve 203. No training or tuning on 203.

1. **Time to 90% on hidden additions.** Follow the [same prediction protocol](character-groups.md#prediction)
   on the five shuffles. Fit an intercept, task entropy and the **odd share**. The primary
   check at update 10,000 is whether the mean absolute error beats both entropy alone
   and entropy with log multiplicity of the leading character. Also compare with using
   the same shuffle size on other seeds. Repeat at 30,000, including the matched subset.
   Secondary predictors in place of the odd share are the within-quartet share, natural
   log of odd power and natural log of total power. The last measures generic growth.
   Report the predicted delay of shuffle 48 relative to shuffle 72.
2. **Leaving the plateau on shuffle 48.** Every 10,000 updates from 10,000 through 80,000,
   retain snapshots before the first 50% ordinary accuracy where the winner belongs to the
   correct quartet on at least 80% of ordinary triples. Count correct winners too. Call an
   exit a first 50% crossing in the next 10,000 updates, checked every 250 updates. This
   threshold tests progress beyond guessing one out of four. We know it need not mark a
   permanent exit. Predict a larger odd share before an exit than before a non-exit.
   Compare every exit with every non-exit, counting a tie as half. Report the counts also
   within each seed. Use the same three secondary predictors, current accuracy and update
   number as controls. These comparisons share snapshots and are descriptive.

On 203 score the first prediction using all three development seeds for fitting. Check
the second within seed 203 alone, recording it as unresolved if either class is missing.
In particular, a run that never visits the plateau cannot test the exit prediction.

## Which measure warned of the next exit?

On seeds 200–202, the first ordinary 50% crossings for shuffle 48 were at 44,000,
71,250 and 40,750. The criterion in `02a832820` retained nine snapshots. In the
three rows marked **yes**, the crossing came within 10,000 updates. Each count
has denominator 16,384. The two shares use all 48 frequencies.

| Seed | Update | Winners in quartet | Correct | Odd share | Within-quartet share | Exit soon |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 200 | 40,000 | 16,214 | 4,053 | 39.20% | 74.06% | **yes** |
| 201 | 30,000 | 14,475 | 3,672 | 13.66% | 18.95% | no |
| 201 | 40,000 | 15,582 | 3,842 | 6.78% | 10.74% | no |
| 201 | 50,000 | 15,916 | 3,846 | 3.90% | 6.10% | no |
| 201 | 60,000 | 16,003 | 3,969 | 10.86% | 17.22% | no |
| 201 | 70,000 | 16,025 | 6,053 | 34.25% | 62.71% | **yes** |
| 202 | 20,000 | 14,066 | 3,603 | 1.61% | 2.07% | no |
| 202 | 30,000 | 16,271 | 4,094 | 1.03% | 1.74% | no |
| 202 | 40,000 | 16,174 | 8,118 | 0.27% | 54.50% | **yes** |

Take the last row. The odd share fell at each measurement. Almost the entire 54.50%
within-quartet share came from characters that separate two pairs but leave opposite
members together. On this checkpoint 7,790 of 16,384 − 8,118 = 8,266 wrong winners
were the answer for the opposite quotient. The model had nearly reached 50% accuracy
while still struggling with this particular distinction.

Compare each of the three exit rows with all six other rows. The odd share wins six
times on seed 200's exit, six on 201's and zero on 202's. The within-quartet share wins
every comparison since the smallest value before exit, 54.50%, exceeds the largest
other value, 18.95%. The last columns restrict both members to the indicated seed.

| Measure | All pairs | Within 200 | Within 201 | Within 202 |
| --- | ---: | ---: | ---: | ---: |
| Odd share, primary | 12 / 18 | — | 4 / 4 | 0 / 2 |
| Within-quartet share | 18 / 18 | — | 4 / 4 | 2 / 2 |
| Log odd power | 13 / 18 | — | 4 / 4 | 1 / 2 |
| Log total power | 16 / 18 | — | 4 / 4 | 2 / 2 |
| Current accuracy | 17 / 18 | — | 4 / 4 | 2 / 2 |
| Update number | 13 / 18 | — | 4 / 4 | 2 / 2 |

Seed 200 has no eligible negative. The secondary within-quartet measure improves
on current accuracy in just one cross-seed comparison. At 40,000 on seed 200 there
were 4,053 correct, fewer than the 4,094 at 30,000 on seed 202, yet the former crossed
in 4,000 more updates and the latter needed 10,750. With only three exits, these
results do not establish an advantage over monitoring accuracy.

### Does this mark the first move away from 25%?

The choice of 50% matters. As a follow-up, keep the nine snapshots and change the
ordinary accuracy threshold. Discard each snapshot at or after its run's first crossing
of the new threshold. Label an exit if the remaining wait is at most 10,000 updates.

| Threshold | Crossing on 200 | Crossing on 201 | Crossing on 202 | Within-quartet share | Current accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30% | 43,250 | 68,000 | 35,250 | 7 / 12 | 12 / 12 |
| 40% | 43,750 | 70,750 | 37,000 | 10 / 15 | 15 / 15 |
| 50% | 44,000 | 71,250 | 40,750 | 18 / 18 | 17 / 18 |
| 60% | 44,250 | 72,000 | 47,500 | 18 / 18 | 17 / 18 |
| 70% | 45,000 | 72,750 | 48,500 | 18 / 18 | 17 / 18 |
| 80% | 46,250 | 73,750 | 49,000 | 18 / 18 | 17 / 18 |
| 90% | 49,500 | 76,000 | 49,250 | 18 / 18 | 17 / 18 |

For instance, at 30,000 on seed 202 the within-quartet share was only 1.74%.
The model reached 40% in another 7,000 updates and 50% in 10,750. That 750-update
margin changes the label. All thresholds from 50% through 90% give identical labels
on this coarse grid. They constitute a single comparison. The data give little
support for using the share to anticipate the first move away from 25%.

## Did the new measures help predict hidden addition?

Here the target is a different event, the first 90% on unseen additions. These are
mean absolute errors in updates, leaving out one seed at a time. The 30,000 matched
column uses only shuffles 48, 72 and 96. The same exclusions and horizon as in the
[earlier comparison](character-groups.md#how-well-did-the-times-transfer-across-seeds)
apply. All eligible runs crossed by 120,000.

| Predictor | 10,000 (15 runs) | 30,000 (10 runs) | 30,000 matched (9 runs) |
| --- | ---: | ---: | ---: |
| Mean at the same shuffle size | 12,117 | 13,721 | 12,694 |
| Entropy alone | 17,469 | 25,550 | 17,929 |
| Entropy and log multiplicity of the leading character | 14,669 | 26,239 | 19,097 |
| Entropy and odd share | 15,260 | 26,837 | 27,465 |
| Entropy and within-quartet share | 19,662 | 26,924 | 27,421 |
| Entropy and log odd power | 18,732 | 19,702 | 19,461 |
| Entropy and log total power | 18,947 | 22,741 | 22,194 |

The primary test at 10,000 failed. Adding the odd share beat entropy alone but lost
to the leading character. Its errors on seeds 200, 201 and 202 were 9,967, 19,374 and
16,440 updates. The predicted delays of shuffle 48 relative to 72 were +21,175, −5,851
and −5,721. The observed delays were +31,000, +42,250 and +30,500. The sign was
right once in three tries. An indication of leaving a particular plateau need not
predict how much longer it will take to generalize addition.

## Reproduction

From `experiments/capri_milli_mixed`, use Bash to generate the [four-answer replays](four-answers.md#reproduction)
for seeds 200, 201 and 202 and read the saved weights.
The reader checks the spatial identities against the spectrum at every checkpoint to
within one billionth of total power. All 66 checks passed.

```sh
set -e
cargo build --release --locked --bin capri-milli-mixed
package=../capri_milli_convergence/units_and_waves
export RUSTFLAGS="-C target-cpu=native"
cargo test --release --locked --manifest-path "$package/Cargo.toml"
cargo build --release --locked --manifest-path "$package/Cargo.toml"
reader="$package/target/release/units-and-waves"
location=runs/why/composition
output="$location/quartet-power"
mkdir -p "$output"
for seed in 200 201 202; do
    ./check_four_answers.sh "$seed"
    "$reader" ambiguity "$location/seed-$seed"/shuffle-{0,24,48,72,96}/weights-{10000,30000}.f32 \
        "$location/seed-$seed"/shuffle-{48,72}/weights-{20000,40000,50000,60000,70000,80000}.f32 \
        > "$output/seed-$seed.tsv"
done
source=../capri_milli_convergence/character_prediction.rs
rustc --edition 2024 -Dwarnings --test "$source" -o "$output/prediction_tests"
"$output/prediction_tests"
rustc --edition 2024 -Dwarnings "$source" -o "$output/predict"
"$output/predict" "$location" --quartets > "$output/development.tsv"
"$output/predict" "$location" --snapshots > "$output/snapshots.tsv"
"$output/predict" "$location" --plateau > "$output/plateau.tsv"
for seed in 200 201 202; do
    awk 'NR > 1 {
        for (level = 30; level <= 90; level += 10)
            if (!seen[level] && 100*$5 >= level*$6) {
                seen[level] = 1
                print FILENAME, level, $1
            }
    }' "$location/seed-$seed/shuffle-48/samples.tsv"
done
```

For seed 203, use `./check_four_answers.sh 203` for the replay. Then run
`./check_quartet_power.sh "$location" "$reader" "$output/predict"`. Append `--wait` to
wait for the replay and the five checkpoints at 120,000. The three files beginning
with `reserved-` contain the predictions, eligible snapshots and within-seed comparisons.
A zero pair count means the comparison is unresolved.

## Follow-up prediction about the two highest scores

The opposite winner count on seed 202 motivated a separate check. Does the answer for
the opposite quotient also rank second when the correct answer wins? Take shuffle 48
at 40,000. Predict that the two answers for q and −q occupy the top two places on
more than 70% of ordinary triples and more than 70% of triples with hidden division
and familiar addition. Require the lower of the two scores to exceed every outside score.
Compare with 30,000 and 50,000 on the same run and with shuffle 72. The checkpoint was
chosen after seeing the winners. This prediction was recorded before measuring the pair ranks.

### From four answers to two on seed 202

Both predictions in `e1ad7fe60` passed. For a nonzero quotient q, shifting its exponent
by 48 multiplies it by −1. Apply the actual naming to q and −q first, then add the same
shift to both names. Count the pair whenever those answers take the first two places in
either order. All counts in this table are out of 16,384.

| Shuffle | Update | Exact quartet, ordinary | Exact pair, ordinary | Exact pair, hidden division | Correct, ordinary |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 | 30,000 | 12,965 | 2,754 | 2,645 | 4,094 |
| 48 | 40,000 | 3,204 | **13,772** | **13,532** | 8,118 |
| 48 | 50,000 | 229 | 5,970 | 6,675 | 15,467 |
| 72 | 30,000 | 97 | 672 | 136 | 7,748 |
| 72 | 40,000 | 2 | 713 | 91 | 14,523 |
| 72 | 50,000 | 0 | 347 | 333 | 16,373 |

At 40,000 the rates were 13,772 / 16,384 = 84.06% and 13,532 / 16,384 = 82.59%.
How often was the opposite answer in the top two when the model was right? On ordinary
triples the opposite won 7,790 times. Even if every such win contributed to the pair
count, that leaves at least 13,772 − 7,790 = 5,982 exact pairs among 8,118 correct
winners (73.69%). For hidden division the same lower bound is
(13,532 − 7,740) / 7,924 = 73.09%.

The addition split changes the picture. At the same checkpoint on hidden addition
with familiar division, the opposite won 15,098 times, the correct answer won once
and the exact pair appeared only 91 times out of 16,384. With both operations hidden,
the counts were 2,172, zero and 11 out of 2,400. Scoring the opposite highly can
coexist with suppressing the held-out sum.

How common was this two-answer stage? In the eight snapshots through 80,000 the
largest ordinary pair counts for shuffle 48 on seeds 200 and 201 were only 2,663 and
3,763. On shuffle 72 the maxima across the three runs were 336, 239 and 713. The
pronounced intermediate stage appeared on one of the six trajectories at this sampling
interval. Its timing fits the change in which characters held power. Causality remains open.

### Replay the ranks

The `pairs` command appends column 24 to the earlier trace. The comparison checks all
23 previous columns against the independently saved replay, including the original
correct counts. All 48 checkpoints matched. Run in the same Bash session as above.

```sh
for seed in 200 201 202; do
    for size in 48 72; do
        target="$output/pairs-$seed-$size"
        target/release/capri-milli-mixed why composition pairs \
            "$location/seed-$seed/shuffle-$size" "$seed" "shuffle-$size" 80000 > "$target.temporary"
        cmp <(cut -f1-23 "$target.temporary") "$location/transition/check-$seed/trace-$size.tsv"
        mv "$target.temporary" "$target.tsv"
    done
done
awk -F '\t' '
    $5 == "0" {
        count = $6
        correct = $7
        four = $13
        opposite = $23
        pair = $24
    }
    $5 == "1" {
        print $1, $2, $3, $4, count+$6, correct+$7, four+$13, opposite+$23, pair+$24
    }
' "$output"/pairs-20{0,1,2}-{48,72}.tsv
```

Read the columns as seed, task, update, test, sample size, correct winners, exact
quartets, opposite winners and exact pairs. The two input rows per test split by
whether the logarithmic name changed.
