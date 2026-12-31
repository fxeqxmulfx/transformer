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
The remaining pairs give retained count and multiplicity at each threshold. The tests check
all 48 × 48 index pairs by counting matching phases directly.
