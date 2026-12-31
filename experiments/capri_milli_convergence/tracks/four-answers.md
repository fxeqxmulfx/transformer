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
