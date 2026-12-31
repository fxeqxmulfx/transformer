# Why would a network get stuck at a quarter of the answers?

At update 40,000 on seed 200 with 48 names shuffled, the model got 4,053 of 16,384 ordinary
test triples right. It made 12,331 mistakes. On 12,161 of them, the winning answer belonged
to a particular set of just three alternatives. Which three?

## A prediction from the shape of the errors

Keep the shift fixed. If the quotient is 1, consider also the quotients 22, 96 and 75.
Multiplying by 22 cycles through the four, since 22² is −1 modulo 97. For any nonzero
quotient take its four multiples by 1, 22, 96 and 75. Apply the actual naming of the task
to each multiple, then add the shift modulo 97. The four resulting answers form our set.
Their numerical distances can vary wildly with the shuffle.

There are 96 / 4 = 24 such groups. In the ordering by powers of 5, moving forward 24 places
multiplies by 5²⁴ = 22 modulo 97. A character of index 4 makes four turns in 96 places.
Moving 24 places advances it by one full turn. Character 44 advances by eleven turns. Both
identify a group, since 4 and 44 each have greatest common divisor 4 with 96. Neither alone
can tell its four members apart. Identifying the group perfectly and guessing uniformly within
it would give 25% accuracy. The test below checks the proposed alternatives directly.

## Exploratory measurements on seeds 200–202

Use the [composition protocol](composition.md). On ordinary test triples both constituent
pairs appeared in training, separately. The triples themselves were held out. Check the fixed
sample of 16,384 every 10,000 updates from 10,000 through 80,000. Count an exact set of four
only when the lowest score inside strictly exceeds the highest score outside. We chose this
measure and the window after looking at the learning curves.

For each task, select the earliest checkpoint with the largest exact-set count in the window.
The two tasks can peak at different steps. The error column counts wrong winners inside the
group on the shuffle of 48, out of all errors at its selected checkpoint.

| Seed | Step, shuffle 48 | Correct | Errors inside group | Exact set, shuffle 48 | Maximum exact set, shuffle 72 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 40,000 | 4,053 | 12,161 / 12,331 | 12,542 | 1 |
| 201 | 60,000 | 3,969 | 12,034 / 12,415 | 11,606 | 0 |
| 202 | 30,000 | 4,094 | 12,177 / 12,290 | 12,965 | 97 |

We also checked the original, logarithm, and shuffles of 24 and 96. The largest exact-set
count in any of those twelve runs was 1,220 / 16,384 (shuffle 96, seed 201, step 20,000).
The 24 groups were chosen after noticing the plateau. The peak counts describe its clearest
moments and overstate what a random checkpoint would show.

Another possibility was that the network was answering with the unshuffled logarithm. On
ordinary test triples whose name changed, that answer won at most 0.4% of the time on the
three shuffles of 48 at step 40,000. There is a weaker trace in the scores. Compare its
score with each other wrong moved name at the same shift, counting ties as half. It won
71.0%, 66.2% and 63.3% of those comparisons. The effect on the ranking does not explain
the identity of the most common wrong answers.

## Follow-up predictions recorded before the next checks

1. Keep the three steps in the table fixed. On the separate sample of 16,384 triples with
   hidden division and familiar addition, predict that more than 80% of errors fall inside
   the group for each shuffle of 48. The counts have been generated but were not inspected
   when setting this threshold. These tests reuse the same models.
2. On seed 203, currently outside the analysis, predict a maximum exact-set rate above 40%
   for the shuffle of 48 and below 10% for the shuffle of 72 in the same eight checkpoints.
   At 30,000 on the shuffle of 48 predict a leading character whose index has greatest common
   divisor 4 with 96, using the unit weighting in [units and waves](units-and-waves.md).
   Predict more checks in the interval [20%, 30%) for ordinary accuracy through update 80,000
   and a later first 90% for hidden additions with 48 names shuffled. Count checks every 250
   updates. Record a missing crossing as censored through 441,047. If both are missing the
   ordering is unresolved.

## Does the group survive unseen divisions?

The first follow-up in commit `4954b2c3f` passed on all three models. For the other two
tests below, which hide addition, the same comparison was exploratory. All four tests use
the checkpoint selected on ordinary triples. Each entry counts wrong winners in the group
divided by all wrong winners.

| Seed | Hidden division | Hidden addition | Both hidden |
| --- | ---: | ---: | ---: |
| 200 | 12,106 / 12,257 | 16,225 / 16,384 | 2,381 / 2,400 |
| 201 | 12,098 / 12,610 | 15,824 / 16,383 | 2,300 / 2,400 |
| 202 | 12,055 / 12,204 | 16,259 / 16,384 | 2,384 / 2,400 |

On the double holdouts the network never picked the correct answer at these steps. It
nevertheless picked one of its three companions at least 2,300 / 2,400 times. The four
candidates need not all get high scores here. The exact set occupied the first four places
on only 23, 37 and 41 double holdouts. Knowing which sums were withheld could suppress the
correct answer. This would explain why guessing uniformly within a group fails on this test.

## What do the units at the denominator encode?

At update 30,000, use the [unit analysis](units-and-waves.md) on all 384 feed-forward units
in the first three blocks at the denominator. Average a unit over the denominators of each
nonzero quotient. Split the variance of those means between the 48 conjugate character pairs,
weighting each unit by its contribution as in `Unit::size`. Sum the weighted powers before
dividing by their total. The leading index is the character pair with the largest share.
This FP32 measurement of the saved weights is separate from the BF16 answer counts.

| Seed | Leading index and share, shuffle 48 | Leading index and share, shuffle 72 | Checks at 20–30%, 48 vs 72 | First 90% on hidden addition, 48 vs 72 |
| --- | ---: | ---: | ---: | ---: |
| 200 | 4 (79.1%) | 11 (75.0%) | 48 vs 2 | 83,500 vs 52,500 |
| 201 | 4 (66.7%) | 5 (8.8%) | 169 vs 22 | 97,500 vs 55,250 |
| 202 | 44 (81.5%) | 24 (74.9%) | 62 vs 7 | 78,750 vs 48,250 |

Count ordinary checks in [20%, 30%) among the 320 checks through 80,000. These counts
measure time in the band even if a run leaves it and returns. The time differences in this
band are 11,500, 36,750 and 13,750 updates. The leads on new additions are 31,000, 42,250
and 30,500. The plateau accounts for only part of the timing difference in this comparison.

The quantity that matters for a single character with index k is the number of quotients
that produce the same phase, gcd(k, 96). The first positive exponent shift that gives an
integer number of turns is 96 / gcd(k, 96), leaving gcd(k, 96) identical phases per group.
This is a property of a learned component. The spectral entropy of the task averages over
all waves before training and does not say which component the network will use.

One of the twelve other runs also had a leading character of multiplicity four. On seed 201,
shuffle 96, character 4 held 70.8% but the exact set peaked at only 1,220 / 16,384 and there
were 21 checks in the band. Conversely character 24 on seed 202, shuffle 72, leaves 24
possibilities per phase, yet that network learned quickly. Other characters, layers and
positions can supply the missing distinctions. The leading character alone is insufficient.

## Can the denominator carry the group to the output?

Before attempting a swap, fix the above three plateau checkpoints and update 120,000 of the
same three shuffles of 48. For each nonzero quotient, denominators 1, 2, 3 and 4, and all
shifts, form a donor by multiplying the numerator by 5 (another group) or 22 (same group).
At the shift, replace the keys and values from the denominator in all layers with the donor's.
Keep all keys and values from the numerator unchanged. Also try the reverse swap as a control.
The denominator token itself is identical in each pair. Test all 96 × 4 × 97 = 37,248
contexts, mixing training and test examples. These are interventions on already selected
networks and examples, with no extra training.

For multiplication by 5, predict more than 80% of denominator swaps land in the donor group
at the plateau, against under 20% for numerator swaps. Predict under 40% give the donor's
exact answer for denominator swaps by either multiplier at the plateau, rising above 85% at
120,000. Evaluate each prediction on each seed. This checks the route of information, leaving
open why training selects that route and how long a different route would have taken.

### The predicted early route failed on all three seeds

Each entry below counts matches out of 37,248. At the plateau the unmodified model picked
the right group 37,035, 36,502 and 36,981 times respectively. Change the donor group by
multiplying the numerator by 5. Which position transfers it?

| Seed | Donor group via denominator | Donor group via numerator | Exact via denominator, ×5 | Exact via denominator, ×22 |
| --- | ---: | ---: | ---: | ---: |
| 200 | 163 | 37,038 | 50 | 9,235 |
| 201 | 571 | 34,748 | 166 | 9,048 |
| 202 | 3 | 28,460 | 1 | 9,059 |

Both predictions about the group in `5f32d2b1b` failed on each seed. The numerator swap
carried the new group 76.4–99.4% of the time. The denominator swap did so at most 1.54%.
The low exact transfer prediction held for both multipliers. A strong character in the
units at the denominator does not identify where the output reads that information.

At 120,000 the denominator swap gave the exact donor answer in 37,183, 37,236 and 37,036
cases for ×22. For ×5 the counts were 37,184, 36,898 and **449**. The prediction of over
85% transfer failed on seed 202 for ×5. Its unmodified model got 37,046 right.

### How special were the two multipliers?

In an exploratory follow-up, replace only the denominator memory. Use four other denominators
(5–8) and shifts 0, 24, 48 and 72 over all 96 nonzero quotients. Each multiplier now has
96 × 4 × 4 = 1,536 examples. Use 1 to check unmodified performance. Multipliers 22, 75 and
96 change the member within a group (4,608 examples). The other 92 change the group
(141,312 examples). Count the exact donor answers across multipliers, including trials
where the unmodified answer was wrong.

| Seed, shuffle 48 | Plateau within | Plateau across | 120,000 within | 120,000 across | 441,047 within | 441,047 across |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 1,147 | 10 | 4,602 | 136,621 | 4,608 | 141,312 |
| 201 | 948 | 895 | 4,605 | 84,721 | 4,608 | 141,312 |
| 202 | 976 | 776 | 4,604 | 2,925 | 4,596 | 109,401 |

On seed 202 at 120,000 the unmodified model got 1,536 / 1,536 right. Every within-group
multiplier transferred at least 1,534 exact answers. No other nonidentity multiplier
transferred more than 86. The gap shrank by the endpoint. On seed 201 the 59.95% across
groups at 120,000 shows how much the single multiplier ×5 overstated transfer in this
broader comparison. Both the denominators and the shifts changed between experiments.

| Seed, shuffle 72 | 120,000 within | 120,000 across | 441,047 within | 441,047 across |
| --- | ---: | ---: | ---: | ---: |
| 200 | 1,065 | 10,788 | 1,559 | 50,440 |
| 201 | 4,265 | 130,770 | 4,322 | 132,554 |
| 202 | 4,608 | 138,870 | 4,608 | 141,307 |

The within-group advantage of the shuffle of 48 is not universal. At 120,000 the
shuffle of 72 on seed 202 transfers almost perfectly across groups too. On seed 201,
shuffle 72 has high transfer even though the network misses most withdrawn divisions.
These contexts include training triples. A memory of particular pairs can also transfer.
The intervention tests dependence on earlier keys and values in a frozen FP32 model.
It can produce combinations of states absent from training. It does not isolate a single
character or establish that removing the four-way ambiguity would speed up training.

## Reproduction

From `experiments/capri_milli_mixed`, replay the BF16 model on the fixed samples. Each
checkpoint must match the original correct counts on all four tests. The output includes
extra checkpoints through 120,000 to inspect the transition out of the plateau.

```sh
cargo build --release --locked --bin capri-milli-mixed
cargo test --release --locked --bin capri-milli-mixed why::composition
location=runs/why/composition
output="$location/transition"
mkdir -p "$output"
for seed in 200 201 202; do
    for task in shuffle-48 shuffle-72 shuffle-24 shuffle-96 shuffle-0 original; do
        target="$output/seed-$seed-$task.tsv"
        target/release/capri-milli-mixed why composition trace "$location/seed-$seed/$task" "$seed" "$task" 120000 > "$target.temporary" || exit 1
        mv "$target.temporary" "$target"
    done
done
```

Rows split each group by whether the permutation actually changed the logarithmic name.
The two rows sum to the sampled counts. Column 13 counts the exact sets. The remaining
columns count wrong winners with the same exponent modulo each listed divisor after undoing
the shift and the naming. A prediction of quotient zero belongs to no group. Column 21 uses
modulus 24. For the ranking comparison use (wins + ties / 2) / (total × alternatives) on
the changed row. This comparison is undefined when there are no alternatives.

```sh
for file in "$output"/seed-20[012]-*.tsv; do
    awk '$4 == "ordinary" && $5 == 0 { right = $7; four = $13; wrong = $21 }
         $4 == "ordinary" && $5 == 1 && $3 <= 80000 && (!step || four + $13 > maximum) {
             maximum = four + $13; step = $3; correct = right + $7; errors = wrong + $21
         }
         END { print FILENAME, step, maximum, correct, errors, 16384 - correct }' "$file"
done
```

Use the same directories to recover the other three tests at the selected steps, the time
in the band and the independent reading of the weights.

```sh
awk '($1 == 200 && $3 == 40000) || ($1 == 201 && $3 == 60000) || ($1 == 202 && $3 == 30000) {
    if (!$5) { errors = $6 - $7; wrong = $21; four = $13 }
    else print $1, $4, wrong + $21, errors + $6 - $7, four + $13
}' "$output"/seed-20[012]-shuffle-48.tsv
for file in "$location"/seed-20[012]/shuffle-*/samples.tsv; do
    awk 'NR > 1 && $1 <= 80000 && 5 * $5 >= $6 && 10 * $5 < 3 * $6 { checks++ }
         END { print FILENAME, checks + 0 }' "$file"
done
package=../capri_milli_convergence/units_and_waves
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path "$package/Cargo.toml" --release --locked
RUSTFLAGS="-C target-cpu=native" cargo test --manifest-path "$package/Cargo.toml" --release --locked
reader="$package/target/release/units-and-waves"
"$reader" characters "$location"/seed-20[012]/*/weights-30000.f32
```

For the swaps, keep the same `reader`, `location` and `output` in Bash.

```sh
for command in swap sweep; do
    "$reader" "$command" "$location"/seed-200/shuffle-48/weights-40000.f32 \
        "$location"/seed-201/shuffle-48/weights-60000.f32 \
        "$location"/seed-202/shuffle-48/weights-30000.f32 \
        "$location"/seed-20[012]/shuffle-48/weights-120000.f32 > "$output/$command.tsv"
done
cat "$output/swap.tsv"
"$reader" sweep "$location"/seed-20[012]/shuffle-48/weights-441047.f32 \
    "$location"/seed-20[012]/shuffle-72/weights-{120000,441047}.f32 > "$output/comparison.tsv"
awk '$2 == "denominator" {
    group = ($3 == 1 ? "clean" : ($3 == 22 || $3 == 75 || $3 == 96 ? "within" : "across"))
    key = $1 " " group
    exact[key] += $6
    total[key] += $4
} END { for (key in total) print key, exact[key], total[key] }' "$output"/{sweep,comparison}.tsv | sort
```

### Check the held-out seed

From `experiments/capri_milli_mixed` after both builds, run the comparison with the same
thresholds and windows on each pair. The first three seeds serve as regression checks.
The fifth argument `--wait` waits for the two completed training runs, checking once a
minute. Without it the command requires both endpoints to be available. It never starts
training or writes to a training directory.

```sh
for seed in 200 201 202; do ./check_four_answers.sh "$seed" || exit 1; done
./check_four_answers.sh 203 "$location" target/release/capri-milli-mixed "$reader" --wait
```

Read `runs/why/composition/transition/check-203/summary.tsv` when complete. The five
comparisons are reported separately. A missing addition crossing ranks after an observed
one. Two censored times leave the comparison unresolved.
