# Can removing a distinction bring back an earlier mistake?

On [seed 202 with 48 names shuffled](quartet-power.md#from-four-answers-to-two-on-seed-202),
the model often gave the four highest scores to the four answers for q, 22q, −q and −22q.
By 40,000 updates it usually put q and −q first. By 50,000 it usually chose q.
Did the changing character powers at the denominator contribute to these choices?

## Intervention fixed before replay

Take a unit after SiLU and before the down projection at the denominator. For each
nonzero quotient q, average that unit's activation on the clean network over all 96
denominators, setting the numerator equal to q times the denominator modulo 97.
Call that average f(q). We can split the within-quartet variation in two.

* Subtracting the value at −q from the value at q and halving gives
  **O(q) = (f(q) − f(−q)) / 2**. This part changes sign on replacing q by −q,
  so it contains exactly the odd characters.
* Average the opposite pair to get A(q) = (f(q) + f(−q)) / 2. Then
  **P(q) = (A(q) − A(22q)) / 2** distinguishes this pair from the other pair.
  On even characters a quarter turn multiplies the phase by +1 for multiples of
  four and −1 for indices with remainder two. The subtraction selects the latter.

Removing both from f(q) leaves (A(q) + A(22q)) / 2, the quartet mean. In the
experiment subtract O, P or their sum from the individual activations in blocks
1–3, using the clean tables throughout. Compute all later attention, activations
and normalizations again. The fourth feed-forward block at the denominator cannot
affect a later position. Leave the numerator and shift computations unedited.

The distinction here matters. We remove the component of the **clean mean**,
leaving variation with the denominator in place. Earlier edits can change what a
later block computes. No constraint forces the final scores to coincide. A known
quotient selects the correction, so this is an intervention on frozen models.
It cannot establish why a circuit arose in training.

For each subtraction also subtract the same vectors after permuting the 96 quotients,
using SplitMix64 shuffles with seeds 1, 2 and 3. Use the same permutation for all
units and layers in one control. Across the full grid this preserves the multiset of
corrections and hence their total squared length in each layer, including after its
linear down projection. It need not preserve the length for an individual example
or after normalization. Include the untouched network.

Use the [composition](composition.md) samples of 16,384 ordinary and 16,384 hidden
division triples, both with familiar additions. Compute all comparisons in the
same FP32 reference model. The older BF16 counts give a numerical cross-check.
Count a top pair or quartet only when its lowest score strictly beats every outside
score. Map each quotient through the actual naming and add the shift before scoring.

## Predictions

The primary comparisons use seed 202, shuffle 48. The choice of checkpoints and
error types uses the earlier observational study. Check each sample separately.
Use ten percentage points as a deliberately large effect, 1,639 of 16,384 triples.

1. At 40,000 removing P should reduce the exact top-pair count by at least 1,639,
   increase wins by the other pair (22q or −22q) by at least 1,639, and keep over
   80% of winners inside the quartet. Expect a larger increase in other-pair wins
   than for O alone and each of the three permuted P controls.
2. At 50,000 removing O should increase opposite wins by at least 1,639, more
   than P alone and each permuted O control. Among examples that were correct
   before the edit and wrong afterwards, expect more than half to switch to −q.

Also inspect 30,000 and 120,000 on this run, both shuffles 48 and 72 at 120,000
on seeds 200–202 and shuffle 72 at 40,000 and 50,000 on seed 202. These are
comparisons across stages and tasks. The central two predictions concern a single
trajectory. Neither split supplies a new independently trained model.

## The early predictions failed

At 40,000 the unmodified model put the correct pair first on 13,808 ordinary
triples. Removing P reduced this by **20**, far short of 1,639. Here are both tests.
The last column gives the range of wins by the other pair under the three controls
for P. All entries are counts out of 16,384.

| Sample | Exact pair before → after | Other pair wins before → after | Winners still inside quartet after | Other pair wins removing O | Control range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 13,808 → 13,788 | 265 → 277 | 16,174 | 265 | 262–270 |
| Hidden division | 13,540 → 13,513 | 454 → 462 | 16,109 | 454 | 446–471 |

At 50,000 removing O increased opposite wins by **7** on ordinary triples and
**31** on hidden division. More than half of the newly wrong answers were opposites,
but these were small groups of examples.

| Sample | Opposite wins before → after | Removing P | Permuted O range | Correct → opposite / all newly wrong after removing O |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 522 → 529 | 596 | 526–533 | 13 / 24 |
| Hidden division | 2,889 → 2,920 | 2,892 | 2,891–2,898 | 36 / 47 |

Neither prediction in `795c26407` met all its criteria on either split. At 30,000
the ordinary correct count was 4,114 with and without removing both components.
At 40,000 it went from 8,116 to 8,108 and at 50,000 from 15,483 to 15,314.
The distinction visible in the spectrum had little influence through the specific
mean activation terms removed in these early checkpoints.

## A different result at 120,000

Look at the same 16,384 ordinary examples on seed 202. There were 16,325 correct
before removing O and 14,809 of **those same examples** were still correct afterwards.
Of the 16,325 − 14,809 = 1,516 losses, 1,251 switched to the opposite answer,
29 to the other pair and 236 outside the quartet. Twelve previously wrong examples
became correct, bringing the new total to 14,821.

For each split below the denominator is the number of initially correct examples
that became wrong. The numerator counts those that switched to the opposite answer.
The control columns give the range of **counts** switching from correct to opposite
under the three permuted subtractions. This late comparison is exploratory.

| Shuffle | Seed | Ordinary | Controls | Hidden division | Controls |
| --- | --- | ---: | ---: | ---: | ---: |
| 48 | 200 | 2,346 / 2,830 | 89–530 | 2,611 / 3,060 | 88–586 |
| 48 | 201 | 4,495 / 4,752 | 550–864 | 4,735 / 5,012 | 738–812 |
| 48 | 202 | 1,251 / 1,516 | 47–196 | 1,673 / 2,046 | 112–270 |
| 72 | 200 | 4 / 344 | 1–1 | 1 / 473 | 0–0 |
| 72 | 201 | 1,708 / 11,805 | 48–110 | 75 / 326 | 0–20 |
| 72 | 202 | 3,491 / 13,086 | 83–393 | 3,729 / 13,187 | 87–313 |

With 48 names shuffled, removing O made the model confuse opposites much more often
than any of the controls on each seed and split. With 72 names shuffled the loss
of accuracy could be greater, but most new errors went elsewhere. For seed 201,
shuffle 72, the unmodified network only got 326 hidden divisions right. The fraction
75 / 326 in that row describes a particularly small subset.

Removing P was less consistent. On ordinary triples in shuffle 48, switching to
the other pair accounted for 620 / 13,703, 2,027 / 5,009 and 2,489 / 2,894 new
errors on seeds 200, 201 and 202. On seed 200 alone, 13,054 of the 13,703 losses
went outside the quartet. A large accuracy drop can reflect broad disruption.

## Further checks specified after the first measurements

* On reserved seed 203 at 120,000, predict that removing O on shuffle 48 switches
  at least 1,000 clean correct answers to the opposite answer, more than each
  permuted control, and that these switches account for more than half of new errors.
  For shuffle 72 predict less than half, unresolved for zero losses. Test each split
  separately. The thresholds reflect the three observed seeds.
* To date the change on shuffle 48, seed 202, fill in the six snapshots between
  50,000 and 120,000 at intervals of 10,000. To distinguish the two possible
  paths to the shift, use [memory swaps](four-answers.md) on these and the earlier
  checkpoints. Replace the keys and values seen by the shift in all four layers,
  at the numerator, denominator or both, keeping the original answer as the
  reference. Multiply the donor numerator by 22 to switch pairs and by 96 to
  switch to the opposite. Replacing both positions supplies the natural donor
  input. Neither the donor nor the mixed states are guaranteed held out.
  Compare how often one position alone transfers the donor pair at 40,000 and
  the donor opposite at 50,000 and later. This follow-up explores the route
  independently of the particular mean subtraction.

## Reproduction

Use Bash from `experiments/capri_milli_mixed` on the saved [composition runs](composition.md).
The Rust program imports the training split and the reference forward pass. It uses
the actual FP32 activations before the down projection.
The largest absolute difference between unmodified FP32 and logged BF16 correct
counts was 20 out of 16,384 over the first 11 checkpoints and two splits.

```sh
set -euo pipefail
location=runs/why/composition
output="$location/quartet-intervention"
mkdir -p "$output"
source=../capri_milli_convergence/quartet_intervention.rs
rustc --edition 2024 -Dwarnings -C target-cpu=native -O --test "$source" -o "$output/intervention_tests"
"$output/intervention_tests"
rustc --edition 2024 -Dwarnings -C target-cpu=native -O "$source" -o "$output/intervene"
replay_intervention() {
    local seed=$1 size=$2
    shift 2
    local target="$output/seed-$seed-shuffle-$size"
    "$output/intervene" "$location/seed-$seed/shuffle-$size" "$seed" "shuffle-$size" 6 "$@" > "$target.temporary"
    mv "$target.temporary" "$target.tsv"
    wc -l "$target.tsv"
}
replay_intervention 202 48 40000 50000 30000 120000
replay_intervention 202 72 40000 50000 120000
for seed in 200 201; do
    for size in 48 72; do
        replay_intervention "$seed" "$size" 120000
    done
done
```

Rows labeled `clean` are unedited. For `odd`, `paired` and `within` (both),
permutation 0 uses the true quotient. The other rows use the three control
assignments. Columns 8–11 partition all winners and 12–15 partition winners on
initially correct examples. Add columns 13–15 to count losses. Columns 16–17
count exact pairs and quartets. Tied winners go to the lowest class index.

For the reserved test use `./check_quartet_intervention.sh "$location" "$output/intervene"`
after the [reserved power comparison](quartet-power.md#reproduction), or append
`--wait` to wait for that comparison. Read `reserved-summary.tsv` alongside both
complete tables. The reserved data play no role in the results above.
