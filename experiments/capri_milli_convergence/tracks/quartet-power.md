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
