# Unbiased NVFP4 backward products

Source: arXiv:2601.22813v2, §3.1, §3.3, Algorithm 1, and Table 1. The
original upward-scale repair is formalized in
`src/Transformer/Quartet/Section3_SRCeilScale.lean`.

## Speed and accuracy of the unbiased backward encoders

How much CPU time buys a useful reduction in backward-product error? Start
with two adjacent FP4 values surrounding each input. Drawing one independent
coin per coordinate costs little. Keeping those same endpoints but choosing
which coordinates move together can buy a much smaller product error.

**Paired rounding.** For two unfinished lanes, move along a line until one
lane hits its upper or lower neighbor. Repeat in the opposite direction to
find the other possible endpoint. If their distances from the current point
are `t` forward and `s` backward, choose the forward endpoint with probability
`s/(s+t)`. This preserves both coordinate means. Choose the signs of the two
velocity components so their projected changes oppose one another. For a
single dot product, the two changes cancel until the final lane rounds.
Processing large projected gaps first can make that last coin much cheaper
in squared error.

For a matrix, use the inner product of the two reference columns to choose
the sign. Consider the current squared projection error plus the variance
that independent endpoint coins would still incur. In expectation, one move
changes this sum by twice the product of the two boundary distances, the two
signed velocities and the column inner product. The chosen sign makes this
change nonpositive. Fresh right rounding after the left draw preserves the
product mean. Combining the two projected variance bounds gives a squared
Frobenius risk at most that of independent **lane** rounding at the same
fixed scales, in exact arithmetic. This comparison applies to the sum over
matrix entries. Individual entries can have different tradeoffs.
[Proofs of the paired updates and product bound](../../src/Transformer/Quartet/Section4_Pivotal.lean) · [Rust encoder](pivotal.rs)

**Finer slot matching.** When the scale is fixed for all sixteen lanes in
a physical group, each four-lane piece, or even each individual lane, can
use its own slot permutation and still form a legal NVFP4 group. A uniform
row slot preserves each coordinate's mean. For a group whose candidate
words use different scales, the encoder permutes whole words together.

| CSV method | What the CPU computes |
| --- | --- |
| `group-1`, `lane-1`, `lane-8` | The first covering E4M3 scale, or the lowest coordinate MSE among the next eight covering scales including the first. One uniform per group or per lane. |
| `pivot-KxL` | Fixed scales chosen from `K` candidates. Pair the remaining lane with the most aligned of the next `L` live reference columns, by absolute cosine. |
| `pivot-sorted` | One covering scale, decreasing projected gap order and the next live lane as partner. |
| `fixed-slots-S`, `tile4-S`, `tile1-S` | One of eight fixed scales per physical group. Sequentially match `S` slots in pieces of sixteen, four or one lane, respectively. |
| `LP-slots-S` | Solve the full block codebook once per group at tensor cap 128 in original coordinate order. Match whole words. `S=1` gives independent group draws. |
| `layout-LP-slots-S`, `layout-LP-static-8` | Fit the previous common layout and both tensor caps by searching 14 candidates on each side. Use the sequential or the prior static assignment. |

Except for the layout search, every configuration uses tensor scale
`max(abs(operand))/(6·128)`. The paired encoder can use one uniform per
lane. The slot encoders reuse eight 64-bit random words for each 128 entries,
including the 64-slot case. The timed path starts with the two rotated
binary64 operands resident on the CPU and ends with both decoded matrices. It includes input-dependent scales, layout, codebook solves,
random-number generation, matching and both draws as applicable. It excludes
the common rotation, bit packing, multiplication, scoring, and the one-time
grid table initialization and conversion of the tensor multiplier to FP32.
The exact means assume ideal uniform draws and inputs inside the brackets
of the actual chosen scales. The Rust draws use a finite PRNG. Training loss and GPU throughput require separate
measurements.

### Measuring the empirical frontier

A configuration is dominated when another takes at most its median time,
has at most its mean product MSE, and improves at least one of those two
quantities. Each method sees the same matrices. Each trial shuffles execution
order using a separate random stream, times each encoder separately, and
scores one realized product against the binary64 reference afterward. The
benchmark discards one warm-up matrix pair for every configuration. The
standard error treats a whole matrix pair as one observation, including the
correlation between its output entries. The CSV also reports the fraction
of 400 paired bootstrap resamples in which a configuration remains on the
frontier. This measures sensitivity to the sampled cases and timings.

### Choosing a setting

The table gives the best measured setting within 5% of the previous
layout-fitted 16-slot encoder's median time, and the lowest MSE in the
entire 31-configuration sweep. The 5% threshold is a reporting choice.
Each cell lists median time in milliseconds and mean squared error per
product entry. Each shape uses a fresh pair of matrices per trial.

| Output | Pairs | Previous 16-slot encoder, ms / MSE | Best within 5% of its time, method and ms / MSE | Lowest observed MSE, method and ms / MSE |
| --- | ---: | --- | --- | --- |
| 1 × 1 | 256 | 191 / 0.02773 | `tile4-64` · 1.49 / 0.001753 | `tile4-64` · 1.49 / 0.001753 |
| 4 × 4 | 72 | 754 / 0.08193 | `tile1-16` · 36.6 / 0.02851 | `tile4-64` · 258 / 0.01527 |
| 16 × 16 | 28 | 3,057 / 0.5398 | `tile1-8` · 33.2 / 0.1912 | `tile1-16` · 167 / 0.1096 |
| 64 × 64 | 12 | 12,300 / 1.339 | `tile1-8` · 326 / 1.003 | `tile1-16` · 1,332 / 0.9021 |
| 256 × 256 | 8 | 51,033 / 1.922 | `LP-slots-8` · 2,193 / 1.985 | `LP-slots-64` · 23,084 / 1.867 |

At 256 × 256, the 5% time budget incurred a small accuracy cost. Allowing
7,271 ms for the original-order block codebook with 32 slots improved
on both axes. It gave MSE 1.888 against the previous encoder's 1.922 in
51,033 ms. The paired reduction was 0.0337 (SE 0.0077). At 64 slots the
MSE difference between the fitted and original layouts was 0.0039
(SE 0.0076), with the original order taking about one third as long.
The widest comparison uses eight independent matrix pairs.

For a single dot product, the cheap paired encoder also gained from its
processing order. Across 8,192 additional pairs, visiting lanes in original
order gave MSE 0.3626 (SE 0.0073) in 24.5 μs. Sorting by projected gap
gave 0.0321 (SE 0.0026) in 37.5 μs. The stochastic error of the last
endpoint choice is large on occasional inputs.

At 16 × 16 the first 31-way sweep favored matching each lane separately.
A follow-up compared that family through the 64-slot limit on 32 new pairs.
Each of the four settings below was on the frontier in all 400 resamples.
The previous layout-fitted 16-slot encoder gave MSE 0.5430 (SE 0.0094)
in 2,995 ms on the same inputs.

| Single-lane slots | Median ms | Product MSE (SE) |
| ---: | ---: | ---: |
| 8 | 32.0 | 0.1861 (0.0034) |
| 16 | 147 | 0.1176 (0.0027) |
| 32 | 873 | 0.09357 (0.00197) |
| 64 | 5,480 | 0.08501 (0.00183) |

Moving from 32 to 64 slots lowered MSE by a further 9.2% at 6.3 times
the encoding latency. A time budget can decide between these settings even
when both improve accuracy over the earlier encoder.

### Reproducing the timing and accuracy measurements

The first sweep compared 25 configurations at seed `20261210`, after
exploratory runs at `20261209`. A second sweep reran all 25 and added
single-lane matching at 8 and 16 slots plus four 64-slot variants. Its
fresh seed was `20261212`. At 16 × 16, a third sweep compared all 31
configurations with two further single-lane settings at 32 and 64 slots
on 32 fresh matrix pairs. The figure uses this sweep for its 16 × 16 panel.
At 64 slots, every value of the two reserved random digits is used.

Times are medians on an Intel Xeon E5-2680 v4 with Rust 1.100.1. Each
matrix-pair worker used one thread pinned to a separate physical core. A
dedicated-core repeat at 64 × 64 reproduced every product error after an
earlier timing worker shared a core. The table uses the repeat. These
frontiers apply to the tested encoders, CPU and input distribution.

From this directory, compile the Rust executable and run the second sweep.
The CSV includes every measured candidate. Rows with `front=true` are the
estimated nondominated set for that output shape. The PDF draws the best
observed error within each encoding-time budget. All generated files stay
under `runs/frontier/`.

```sh
mkdir -p runs/frontier
rustc --edition=2024 -O -C target-cpu=native scale_mixture.rs -o /tmp/quartet-frontier
taskset -c 6 /tmp/quartet-frontier --frontier 256 1 20261212 extended > runs/frontier/extended-1.csv
taskset -c 1 /tmp/quartet-frontier --frontier 72 4 20261212 extended > runs/frontier/extended-4.csv
taskset -c 2 /tmp/quartet-frontier --frontier 28 16 20261212 extended > runs/frontier/extended-16.csv
taskset -c 3 /tmp/quartet-frontier --frontier 12 64 20261212 extended > runs/frontier/extended-64.csv
taskset -c 4 /tmp/quartet-frontier --frontier 8 256 20261212 extended > runs/frontier/extended-256.csv
taskset -c 14 /tmp/quartet-frontier --frontier 32 16 20261214 lanes > runs/frontier/lanes-16.csv
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=runs/frontier frontier_plot.tex
```

For the first sweep use `full`, seed `20261210`, and 384, 128, 40, 16,
and 8 pairs in the same shape order. The inexpensive scalar repeat uses
`--frontier 8192 1 20261211 fixed`. Substitute an available physical core
for each `taskset` index on another host.

Long runs accept a checkpoint directory after the sweep name. Each recorded
observation belongs to a matrix pair and a method. An optional zero-based
`INDEX/COUNT` assigns whole matrix pairs to workers, so competing methods
for a given pair always run on the same thread. Rerun a worker to resume.
Pass `report` in place of `INDEX/COUNT` after all workers finish to compute
the joint frontier. Checkpoints are specific to the executable, seed, shape,
pair count, and sweep. Use a separate directory when changing machines.
For example, the final 256 × 256 measurement used these four workers.

```sh
for i in 0 1 2 3; do
  taskset -c "$((10+i))" /tmp/quartet-frontier --frontier 8 256 20261212 extended runs/frontier/records "$i/4" &
done
wait
/tmp/quartet-frontier --frontier 8 256 20261212 extended runs/frontier/records report > runs/frontier/extended-256.csv
```

[Rust benchmark](frontier_evaluation.rs) · [Encoder configurations](frontier.rs)

## Fitting the right operand after drawing the left

Consider two groups with unit scale and fourteen zero lanes each. The two
possible words in the live lanes are `(1, 1/2)` and `(1/2, 1)`; a fair coin
gives mean `(3/4, 3/4)`. On the left, keep the first group fixed at
`(1, 1/2)` and use the coin for the second group. Both right groups use
the fair law. The exact dot product is 9/4. Whichever pair of right words
is fixed in advance, its expected squared error over the left draw is
1/32. Now draw the first right word with a fresh coin. If it agrees with
the first left word, choose the second right word to disagree with the
second left word, and vice versa. Each right word is still fair after
conditioning on the left. Every dot product is exactly 9/4.

In general, fix the original matrices, rotation, layout, and tensor scales.
Fit the left groups against the original right input, then draw the entire
left matrix Â. Fit the right groups against Â, using fresh right pools and
uniform slots. Every matching permutes the same words within a group, so
every right coordinate has its prescribed conditional mean. In real
arithmetic, E[B̂ | Â] = B and E[Â] = A imply E[ÂB̂ᵀ] = ABᵀ. Expanding the
squared Frobenius error gives

```text
E ‖ÂB̂ᵀ − ABᵀ‖² = E ‖(Â − A)Bᵀ‖² + E ‖Â(B̂ − B)ᵀ‖².
```

The mixed term vanishes after conditioning on Â. This gives a separate
fitting objective for each stage. The encoder projects each candidate block
against its reference rows once, inserts blocks in decreasing order of
projected energy, then makes up to three refinement sweeps using the cached
projections. Opposite sorting minimizes a scalar assignment. For multiple
reference rows the Hungarian algorithm solves each block assignment. Joint
optimization over all groups remains heuristic. Eight or sixteen stratified
slots use the same eight random words per 128 entries. The Rust reference
uses binary64 and emits decoded NVFP4 values.
[Lean proofs](../../src/Transformer/Quartet/Section4_Sequential.lean) · [Rust encoder](sequential.rs)

Each Gaussian trial compares the old static eight-slot coupling with both
sequential variants on the same inputs, selected block laws and jitter.
MSE is per output entry, with 128 contraction coordinates. The static
estimate integrates both final slots. For the two terms above, the sequential
estimate integrates all left slots in the first term and all right slots
conditional on one realized left matrix in the second. Parentheses give the
standard error of the paired improvement across independent matrix pairs.

| Output | Pairs | Static 8 | Sequential 8 | Sequential 16 | Static 8 minus sequential 16 (SE) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 1 | 4,096 | 0.0991 | 0.0911 | 0.0279 | 0.0712 (0.0020) |
| 4 × 4 | 512 | 0.2385 | 0.1844 | 0.0845 | 0.1540 (0.0021) |
| 16 × 16 | 128 | 0.7703 | 0.6978 | 0.5448 | 0.2255 (0.0023) |
| 64 × 64 | 32 | 1.5021 | 1.4554 | 1.3304 | 0.1718 (0.0021) |
| 256 × 256 | 8 | 2.0041 | 1.9795 | 1.9092 | 0.0949 (0.0019) |

The relative gain of sixteen slots over the predecessor ranges from 72%
for one dot to 4.7% for the widest matrix. MSE can change differently on
other input distributions. The proof applies for each fixed input with
the stated mean conditions. These experiments measure backward products
on a CPU. Training loss and accelerator throughput remain open.

Run from this directory. The arguments are the number of matrix pairs,
the rows on each side, the worker count, and the seed.

```sh
rustc --edition=2024 -O scale_mixture.rs -o /tmp/quartet-sequential
/tmp/quartet-sequential --sequential 4096 1 4 20261207
/tmp/quartet-sequential --sequential 512 4 3 20261207
/tmp/quartet-sequential --sequential 128 16 3 20261207
/tmp/quartet-sequential --sequential 32 64 2 20261207
/tmp/quartet-sequential --sequential 8 256 2 20261207
```

## Coordinating rounding across groups for the backward product

Suppose two groups each contribute 0.75 to a dot product with an exactly
encoded ones vector. At scale one, each contribution rounds to 0.5 or 1
with equal probability. Independent rounding gives squared error 0.125
in expectation. Flip one coin and use opposite outcomes in the two groups.
Each still rounds to 0.5 half the time, but their sum is always 1.5. This
example and the mean and matching identities below are proved in Lean.
[Coupling proofs](../../src/Transformer/Quartet/Section4_Coupling.lean)

The reference keeps the previous encoder's coordinate order, tensor scales
and distribution over legal outputs for each group. For each group, draw
one uniform number `u`, then sample its existing distribution at the eight
quantiles `(u+j)/8`, for `j=0,…,7`. A uniformly selected slot recovers the
original word probabilities when averaged over `u` because each slot covers one
eighth of the unit interval. Relabeling the eight slots preserves their
contents. Use a common uniform slot for a whole row so that the relabelings
determine which groups round up or down together. The emitted row contains
the usual NVFP4 words. In the Rust sampler the upper 53 bits of each random
word supply its jitter. Three disjoint low bits supply the final slot, so a
128-entry row still uses eight random words.

The matchings can depend on **both** candidate pools. Conditional on the
pools, the final operand slots are independent and neither relabeling
changes a row's mean. The expected product at this stage is the product
of the two pool means. Averaging the independently generated pools then
recovers the full-precision product, entry by entry, in real arithmetic.
Coordinate MSE is preserved. With an exact identity matrix on the other
side, the output consists of those coordinates and its total MSE is
therefore preserved too.

### Fitting the slot assignments

For each row, project a candidate group's eight centered words against
the opposite operand. For each slot, add the new contribution to the sum
from its other groups. In the squared residual, the only term that depends
on the assignment is twice the inner product of those two contributions.
A dynamic program over the 256 subsets of eight words
finds the minimum-cost bijection. A random cyclic shift gives independent
assignment cost on average, so the minimizing bijection can only improve
or tie that cost.

Initially the opposite groups draw independently. Only their means enter
the cross-group terms in the squared product error. Fit the left rows
against these means, then the right rows against all eight possible outputs
of every fitted left row. Refit each side once against the fitted opposite
side. Row draws are reused for all entries involving that row. The fitting
objective sums squared error across the matrix; an individual entry's
variance can increase. A binary64 check retains independent slots if the
fitted sum of conditional variances is larger. Both plans have the same
conditional mean, so the check needs no target product.
[Rust encoder](coupling.rs)

### Matched Gaussian matrix products

Each trial uses independent Gaussian operands and 128 contraction
coordinates, with input seed `20261206`. The two columns use exactly the
same block laws. For each set of pools the reference integrates out all
final slots, then averages over independent matrix pairs. Parentheses give
the standard error of the paired MSE reduction across matrix pairs.

| Output shape | Matrix pairs | Independent product MSE | Coupled product MSE | Paired reduction (SE) |
| --- | ---: | ---: | ---: | ---: |
| 1 × 1 | 4,096 | 1.911 | 0.103 | 1.807 (0.009) |
| 4 × 4 | 512 | 2.284 | 0.233 | 2.052 (0.010) |
| 16 × 16 | 128 | 2.550 | 0.774 | 1.776 (0.007) |
| 64 × 64 | 32 | 2.630 | 1.509 | 1.121 (0.005) |
| 256 × 256 | 8 | 2.629 | 2.013 | 0.616 (0.003) |

The relative MSE reduction fell from 94.6% for one dot product to 23.4%
for the widest matrices. The previous layout-matched MS-EDEN control with
independent group draws had sampled product MSE 2.427 (SE 0.012) at
256 × 256. The coupled unbiased encoder gave 2.009 (SE 0.013) when drawing
one product per matrix pair at that size. The widest test used eight
independent pairs.

The encoder performs substantial work before issuing a single rounded
product. One fitting pass against a fully coupled opposite operand
computes eight-by-eight candidate projections, equivalent in scalar
multiplications to 64 full-length dot products per output entry for the
projections alone. The implementation is a CPU accuracy reference. Packed
GPU throughput and training loss remain unmeasured.

Run from this directory. The CLI reports the integrated risks, a separate
single emitted product, and the previous independently rounded MS-EDEN
control on the selected layout. [Evaluation code](coupling_evaluation.rs)

```sh
rustc --edition=2024 -O -C target-cpu=native scale_mixture.rs -o /tmp/quartet-couple
/tmp/quartet-couple --couple 4096 1 4 20261206
/tmp/quartet-couple --couple 512 4 3 20261206
/tmp/quartet-couple --couple 128 16 2 20261206
/tmp/quartet-couple --couple 32 64 2 20261206
/tmp/quartet-couple --couple 8 256 3 20261206
rustc --edition=2024 -O --test scale_mixture.rs -o /tmp/quartet-coupling-tests
/tmp/quartet-coupling-tests
```

## Choosing which coordinates share a scale

Suppose one block contains sixteen ones and another contains sixteen copies
of `5/4`. Both are exactly representable at tensor scale 1, with FP4 code 1
and respective FP8 group scales 1 and `5/4`. Now exchange the first entries
of the two blocks. In either mixed block, even the best real group scale
and signed FP4 codes incur squared error of at least `1/400` on a pair of
lanes containing 1 and `5/4`. Every draw pays this cost. Undo the exchange
and the error is zero. Lean checks the bound for all FP4 directions and for
randomized encodings. [Layout separation proof](../../src/Transformer/Quartet/Section4_Regrouping.lean)

For a backward product `A Bᵀ`, apply the same permutation to the contraction
coordinates of **every row on both sides** after the common Hadamard rotation.
Each output still pairs the same entries and sums the same products. Choose
the permutation using the unrounded operands. With independent operand
rounding, every product entry has the correct expectation conditional on
those inputs, the fixed rotation and the chosen layout. The earlier
fixed-group lower bound applies to the groups that produced it. Moving
coordinates between groups changes which values have to share a scale.
[Matrix expectation proof](../../src/Transformer/Quartet/Section4_Regrouping.lean)

### Measuring a shared permutation

Each trial draws two independent Gaussian matrices with 128 contraction
coordinates. The rows are sampled in already rotated coordinates, as in the
fixed-layout evaluation. Every row on a side uses the same tensor scale.
Coordinate MSE averages the conditional expected rounding loss over both
operands. Product MSE compares the sampled matrix with its full-precision
product and averages over all entries. The independent sampling unit for
standard errors is a whole matrix pair.

| Output shape | Matrix pairs | Fixed → regrouped coordinate MSE | Fixed → regrouped product MSE | Paired product MSE reduction (SE) |
| --- | ---: | ---: | ---: | ---: |
| 1 × 1 | 8,192 | 0.010077 → 0.006111 | 2.651 → 1.955 | 0.697 (0.054) |
| 4 × 4 | 1,024 | 0.010140 → 0.008550 | 2.599 → 2.250 | 0.349 (0.039) |
| 16 × 16 | 256 | 0.010180 → 0.009838 | 2.625 → 2.553 | 0.072 (0.020) |

Both columns compare the same unbiased whole-block encoder. Sharing the
permutation across more rows reduced its advantage on these Gaussian inputs.
The fitted order won the coordinate-MSE comparison in all 9,472 trials.

| Output shape | Original MS-EDEN product MSE | MS-EDEN with the fitted order | Unbiased single-scale SR with the fitted order |
| --- | ---: | ---: | ---: |
| 1 × 1 | 2.430 | 1.816 | 2.975 |
| 4 × 4 | 2.359 | 2.071 | 3.697 |
| 16 × 16 | 2.408 | 2.342 | 4.590 |

Applying the same fitted order to MS-EDEN also reduced its product MSE,
and that control had the lowest measured product MSE at every size. The
guarantee for the whole-block repair comes from reproducing the mean of
every regrouped block. Under MS-EDEN, all outputs at a fixed rotation and
layout lie along the chosen FP4 direction within each group. The expected
block can reproduce the input only if the two directions align. Replacing
the whole-block solve by single-scale SR retains exact means but increased
product MSE in all three comparisons against the fixed whole-block repair.

Sorting and gathering columns, fitting group scales, and evaluating two
layouts all add encoder work. These CPU measurements cover rounding error.
Training loss and packed GPU throughput remain unmeasured.

### Fitting and reproducing the layout

The search uses ordinary unbiased FP4 rounding to score candidate swaps.
At tensor scale `T = max|operand|/(6·128)`, try every covering positive
E4M3 scale for each row and group. For a value between dequantized
neighbors `a ≤ x ≤ b`, its squared error in expectation is `(x−a)(b−x)`.
Add this cost across rows on both sides. An infeasible assignment has
infinite cost.

Start once with the identity order and once with columns sorted by their
total squared magnitude. At the current scales, score all swaps between
groups, accept disjoint improving swaps in descending order of improvement,
and refit the scales. Stop when the score ceases to decrease or after twelve
sweeps. Keep the layout with the smaller score. Evaluate both that layout
and the original order with the 14 tensor-scale candidates of the full
codebook encoder below, choosing one tensor scale per operand. Use the
order with lower aggregate conditional coordinate MSE. This last comparison
includes the original order, so trying a layout can only improve or tie
that objective in exact arithmetic. Product MSE is measured separately.
[Layout search](regroup.rs) and [paired evaluation](regroup_evaluation.rs)

Run from this directory. The arguments are the independent trial count,
rows per side, worker count, and input seed.

```sh
rustc --edition=2024 -O -C target-cpu=native scale_mixture.rs -o /tmp/quartet-regroup
/tmp/quartet-regroup --regroup 8192 1 7 20261205
/tmp/quartet-regroup --regroup 1024 4 4 20261205
/tmp/quartet-regroup --regroup 256 16 3 20261205
```

## Sampling a whole NVFP4 group

Can the best unbiased rounding of a block require three different scales?
Take tensor scale 1 and measure each coordinate in units of `1/1024`.
Consider three legal outputs whose first two coordinates are `(12,6)`,
`(14,7)` and `(15,5)`, with zeros in the remaining fourteen. All three
lie at squared distance `5/2` from `(13.5,5.5)`. An exhaustive integer
check of every E4M3 scale and pair of signed codes shows these are the
only closest outputs. The first can use group scales `{1,2,3,6}/512`,
the second requires `7/512`, and the third requires `5/512`.

Choose the input at their centroid, `(41/3,6)`. Drawing each word with
probability one third reproduces both coordinates in expectation. For any
random output with that mean, its expected squared distance to the center
equals its expected squared error plus the fixed squared distance from the
centroid to the center. The three-word law therefore attains the minimum.
Equality requires using only these three nearest words, and the centroid
requires all three. Every policy restricted to two group scales at this
tensor scale incurs strictly greater error. [Exact integer regression](codebook_tests.rs)

For a general rotated input block, assign a probability to each legal
output. Minimize expected squared error subject to sixteen coordinate
mean equations and total probability one. At a fixed tensor scale this
is a finite linear program. Whenever the block fits the dynamic range,
a feasible distribution exists, and an optimal basic solution uses at
most seventeen words. One uniform draw selects one of those words. The
stored output still has one E4M3 scale and sixteen E2M1 codes. Independent
draws for the two operands give the exact expected backward dot product
at any fixed common rotation in real arithmetic. Lean proves feasibility,
the distance bound, its equality criterion, and the backward product.
[Lean proofs](../../src/Transformer/Quartet/Section3_Codebook.lean)

### Error on matched inputs

The evaluation uses 20,000 independent pairs of standard Gaussian
128-vectors, seed `20261204`. Each method receives the same vectors and
rounding uniforms. Coordinate MSE integrates over the output probabilities.
Dot-product MSE uses one independent rounding draw per group and operand.
Parentheses give one standard error across pairs.

| Backward quantizer | Coordinate MSE (SE) | Dot-product MSE (SE) |
| --- | ---: | ---: |
| Original MS-EDEN | 0.009298 (0.000008) | 2.355 (0.025) |
| Previous unbiased two-scale repair | 0.012372 (0.000008) | 3.188 (0.033) |
| Unbiased whole-group repair | 0.010051 (0.000007) | 2.605 (0.027) |

The paired reductions from the two-scale repair are `0.002321 ± 0.000002`
in coordinate MSE (18.8%) and `0.583 ± 0.042` in dot-product MSE (18.3%).
Even with only the two tensor-scale candidates used by the previous repair,
the whole-group search reaches coordinate MSE `0.010186`. The larger
tensor-scale search accounts for the remaining decrease to `0.010051`.

How much lower could an unbiased encoder go on these same inputs?
Allow each output group to use *any* nonnegative real scale. This includes
all positive tensor scales and all E4M3 group scales. For any center `c`,
the squared distance to the nearest legal output, less the squared distance
from the input to `c`, lower-bounds the expected squared block error.
Optimizing centers numerically in this enlarged format gives a mean
per-coordinate lower bound of **0.009521** (SE 0.000006). This leaves at
most 5.3% further improvement over the whole-group result on the sample,
subject to numerical precision. The bound exceeds MS-EDEN's measured error
by `0.000223 ± 0.000005` in the paired comparison. It applies to encoders
whose mean recovers each input at a fixed rotation, with the same FP4 group
layout. The dot-product comparison is empirical. Training loss and packed
GPU throughput remain unmeasured.

### Search and reproduction

The Rust reference searches all 126 positive finite group scales implicitly.
At each simplex step it finds the nearest block to a dual center by rounding
each coordinate to its nearest signed FP4 code at each candidate group scale.
For the unrestricted-scale bound, a nearest code can change only as the
shared scale crosses one of seven FP4 midpoints per nonzero coordinate.
The evaluator sweeps those changes and projects the center onto each
candidate direction. The reported numbers use binary64 arithmetic.
[Reference solver](codebook.rs)

For a nonzero 128-value chunk, use `T = max|y|/(6C)` and compare `C=256`,
`C=448`, and `C=96,104,…,184`. Choose the tensor scale with the smallest
sum of expected group errors before sampling. On numerical failure for a
candidate group, use unbiased rounding at the upward group scale. Retain
the previous two-scale policy if its expected error is lower. In this run
one of 4,480,000 candidate group solves used the upward fallback. Every
selected chunk used the new policy. The maximum coordinate mean residual
over successful solves was `2.7e-15` or less. The largest difference
between selected chunk MSE and its lower bound over the tested tensor
scales was below `1.6e-16`. The search is a CPU reference for comparing
quantizers and costs more encoder work than the two-scale method.

Run from this directory. The last argument sets the worker count.

```sh
rustc --edition=2024 -O -C target-cpu=native scale_mixture.rs -o /tmp/quartet-codebook
/tmp/quartet-codebook --codebook 20000 12
rustc --edition=2024 -O --test scale_mixture.rs -o /tmp/quartet-codebook-tests
/tmp/quartet-codebook-tests
```

## Choosing between two E4M3 scales

Can we keep one random draw per group and bring the error closer to MS-EDEN?
Consider an entry equal to `17/16` with tensor scale 1. At group scale 1,
unbiased FP4 rounding uses the neighbors 1 and 1.5, giving MSE `7/256`.
At group scale `9/8`, the neighbors are `9/16` and `9/8`, giving `8/256`.
Choose either scale with probability one half and emit FP4 code 1 in both
branches. The mean is exactly `17/16` and the MSE falls to `1/256`.

All 16 entries have to agree on the scale. Given two candidate scales and
a probability `w` for the first, a pair of codes represents two dequantized
values `a,b` with mean `m = w a + (1−w)b` and variance `w(1−w)(a−b)²`.
For each entry, find two such pairs with means `L ≤ x ≤ H`. Use the upper
pair with probability `p = (x−L)/(H−L)`, taking `p=0` for coincident means.
One group uniform draw implements both choices. Its branch at `w` sets
the common scale. Within that branch, its fractional position selects each
entry's code using that entry's own threshold. The output stores one E4M3
scale and sixteen E2M1 codes.

The mean is `(1−p)L + pH = x`. The exact squared-error objective is
`(x−L)(H−x) + (1−p)V_L + p V_H`, where the two variances come from the scale
choice at the endpoints. Selection minimizes the group sum of these expected
errors **before** the draw. The ordinary upward-scale repair is among the
candidates, so total expected squared vector error is no greater on any
input in exact arithmetic. Dot-product variance depends on within-group
correlations. With independent draws for the two operands and a common
fixed rotation, the expected dot product is exact for the inputs supplied
to the backward multiplication.
[Mean and MSE proofs](../../src/Transformer/Quartet/Section3_ScaleMixture.lean)
and [coverage and backward-product proofs](../../src/Transformer/Quartet/Section3_ScaleMixtureGemm.lean).

### Matched Gaussian comparison

The Rust evaluation used 20,000 independent pairs of 128-dimensional standard
Gaussian vectors, seed `20261204`. It samples the vectors in rotated
coordinates, which have the same joint Gaussian law under any fixed common
orthogonal rotation. Coordinate MSE integrates the rounding moments for
each input. Dot-product MSE uses one rounded product per pair against the
full-precision product. Parentheses give standard errors across independent
pairs. Each method sees the same inputs and the same underlying uniforms.

| Backward quantizer | Coordinate MSE (SE) | Dot-product MSE (SE) |
| --- | ---: | ---: |
| Original MS-EDEN | 0.009298 (0.000008) | 2.355 (0.025) |
| Previous repair, upward scale | 0.021283 (0.000015) | 5.580 (0.059) |
| Best single scale searched | 0.017725 (0.000012) | 4.640 (0.050) |
| Two scales, equal probabilities | 0.012790 (0.000009) | 3.250 (0.034) |
| Two scales, searched probabilities | **0.012372 (0.000008)** | **3.188 (0.033)** |

Relative to the previous repair, the last row reduces coordinate MSE by
41.9% and dot-product MSE by 42.9%. The paired reductions are
`0.008911 ± 0.000009` and `2.392 ± 0.065` (one SE). Its coordinate MSE
is 1.33 times that of MS-EDEN on these inputs. On the aligned example below
with entries 6 and 0.75, the search can represent both exactly using
dequantization scale 1.5. Here even the single-scale search eliminates the
previous repair's dot-product variance.

### Search and reproduction

The candidate tensor scales for a nonzero chunk are `max|y|/(6C)` for
`C ∈ {448,256}`. Within each group let `k` be the first positive E4M3 code
whose scaled FP4 maximum reaches the largest entry magnitude. Search high
scale codes from `k` to `k+6` and low codes from `k−4` to the high code,
clamped to the positive finite E4M3 range. The first scale has probability
1/4, 1/2, or 3/4. Discard pairs whose weighted maximum misses the group peak.
Choose one tensor scale for the whole chunk by summing the best group scores.
The search considers up to 154 distinct candidates per group per tensor
scale before the range check. A single-scale candidate uses the original
signed SR threshold directly.

For a fixed candidate, increasing one branch's output from `a` to `b`
increases its second moment by `(b−a)(a+b)` and its mean by `b−a`, both
weighted by that branch's probability. Thus the cost per unit increase in
mean is `a+b`. Starting at zero, the evaluator merges the two branches'
successive FP4 steps in order of increasing cost to obtain the lower convex
hull for each magnitude. It interpolates on this hull and restores the
sign. Tests check the hull against exhaustive enumeration and independently
integrate the emitted codes over the coin intervals.

The proof uses real tensor scales, continuous uniforms, and real accumulation.
The Rust reference uses binary64. Candidate enumeration adds encoder work.
Training loss and packed Blackwell throughput for this variant remain unmeasured.
Run the reference and its checks from this directory.

```sh
rustc --edition=2024 -O scale_mixture.rs -o /tmp/quartet-scale-mixture
/tmp/quartet-scale-mixture 20000
rustc --edition=2024 -O --test scale_mixture.rs -o /tmp/quartet-mixture-tests
/tmp/quartet-mixture-tests
```

## Scale policy and guarantee

For each rotated chunk `y` of 128 values, choose the FP32 tensor scale
`T = max|y|/(6·448)` when `y ≠ 0` (and `1/448` otherwise). For each group of
16 values, choose the smallest E4M3 value at least `max_g|y|/(6T)`; a zero
group uses the representable E4M3 value `1`. Round **every FP4 element**
stochastically with its own coin. The Lean theorem
`integral_rhtInv_qSRCeilScale` proves that, for every input and every fixed
RHT seed, the expected inverse-rotated vector equals the input. The tensor
scale is an exact real in the Lean model, as in the paper formalization.

## Error measurement

The reference evaluator computes the exact rounding-coin moments from the two
adjacent grid values. If `z = y/(gT)` lies between FP4 values `a ≤ z ≤ b`,
then the dequantized SR value has mean `y` and expected squared error
`(y − gTa)(gTb − y)`. For MS-EDEN, the evaluator uses Algorithm 1's RTN FP4,
per-group EDEN factor, and SR FP8 correction, then adds squared conditional
bias and variance. It samples only the Gaussian input vectors. Orthogonality
and rotation invariance of a standard Gaussian make the rotated-input MSE
equal to the inverse-rotated MSE.

The run used 100,000 independent `N(0,1)` vectors of dimension 128, seed
`20260929`. Entries are per-coordinate MSE; `SE` is the standard error across
sampled vectors. Table 1's values are included as a cross-check.

| Method | MSE | SE | Table 1 MSE |
| --- | ---: | ---: | ---: |
| Paper `Q_SR`, RTN E4M3 groups | 0.023611 | 0.000010 | 0.0235 |
| Corrected SR, upward E4M3 groups | 0.021283 | 0.000010 | — |
| SR, constant E4M3 group scale `1` | 0.024048 | 0.000011 | — |
| MS-EDEN, paper clipping factor | 0.009295 | 0.000005 | 0.0094 |

The corrected SR policy reduces Gaussian MSE by about 9.9% relative to the
paper's `Q_SR` baseline, while its MSE is 2.29 times that of MS-EDEN. The
MS-EDEN row measures error, not the validity of its exact unbiasedness claim:
the same reference evaluator reproduces the formal counterexample's mean
first coordinate `101/102` for `e₀ + e₁/10` at dimension 128.

## One draw per group on the backward pass

For a fixed rotation, Algorithm 1 chooses the FP4 codes before it draws
the FP8 scale. Every possible output of one group therefore points along
the same line. With a nonzero EDEN denominator and a corrected scale in
`[0,448]`, the mean has exactly the right projection along the input group.
It recovers the whole group at that rotation precisely when the RTN vector
and the input group are collinear. At dimension 128, with the paper's
clipping factor and independent scale draws for the two operands, the
expected MS-EDEN dot product of `e₀ + e₁/10` with `e₁` is `101/510`.
Their exact dot product is `1/10`.
[Projection proof](../../src/Transformer/Quartet/Section3_EdenProjection.lean)
and [dot-product witness](../../src/Transformer/Quartet/Section3_EdenGemm.lean).

Use the upward group scales above and draw one uniform number for each group.
Each of its 16 entries uses that same number to choose between its own FP4
neighbors. At a fixed rotation each entry has the correct mean. Give the
two operands independent rounding draws and the expected product of each
pair of entries factors. Summing yields the original dot product, including
`1/10` on the witness. The proof covers the operands presented to the
backward GEMM and models the tensor scale and accumulation in real arithmetic.
[Group rounding and GEMM proof](../../src/Transformer/Quartet/Section3_GroupSR.lean)

Sharing a draw preserves each entry's squared error **in expectation**.
Consequently the corrected SR row above also gives the shared-draw policy's
Gaussian per-coordinate MSE. Dot-product variance can change. For example,
take a single rotated group with one entry equal to 6 and fifteen equal to
0.75. Its dequantization scale is 1. Each 0.75 rounds to 0.5 or 1 with
equal probability. Against an all-ones operand, which is reproduced exactly,
the variance is `15/16` for independent entry draws. A shared draw moves all
fifteen together, giving variance `225/16`. This tradeoff matters even
though both dot products have the correct mean.

### Single-draw error on the two-coordinate product

How much single-draw noise does the independent lane repair pay to recover
the mean on this witness? Take `x = e₀ + e₁/10`, `y = e₁` and
`c = 1/√128`. For every sign seed the rotated `y` entries have magnitude
`c`. Half of the rotated `x` entries have magnitude `1.1c` and half
`0.9c`. Each 16-value group has eight of each magnitude. The GPU lane
policy uses tensor scale `max|operand|/(6·128)` and the first covering
E4M3 group scale. In exact arithmetic every group scale on these operands
is 128. Therefore all entries of `y` and the larger entries of `x` are
represented exactly.

The smaller entries use the FP4 codes 4 and 6. In units of `c` the
dequantized magnitudes are `11/15` and `11/10`, bracketing `9/10`.
Selecting the upper with probability `5/11` gives mean `9/10` and
variance `(9/10 − 11/15)(11/10 − 9/10) = 1/30` in those units.
Multiplication by the exact right operand gives variance `c⁴/30`
per uncertain product term. The 64 independent rounding coins give
**dot-product MSE `64c⁴/30 = 1/7680`**. This derivation uses ideal
uniform draws and exact arithmetic.

For MS-EDEN the Lean witness gives mean `101/510`. Its squared bias alone
is `(101/510 − 1/10)² = 25/2601`. Thus its single-draw MSE is at least
73.8 times the lane repair's on this input. This is an input-specific
comparison. The Gaussian coordinate-MSE experiment above favors MS-EDEN.
[Exact mean of the original product](../../src/Transformer/Quartet/Section3_EdenGemm.lean) · [Nonclipping stochastic rounding](../../src/Transformer/Quartet/Section3_SRCeilScale.lean)

The win persists for `x = e₀ + t e₁` throughout `1/10 ≤ t ≤ 3/20`.
In units of `c` the input magnitudes are `1+t` and `1−t`. The provisional
MS-EDEN grid maximum is `s = 3200/527`. The two normalized magnitudes
`s` and `s(1−t)/(1+t)` round to codes 6 and 4 throughout the interval.
The group correction gives the expected multiplier on those codes, in
units of `c`, as
`[(1+t)²+(1−t)²]/[6(1+t)+4(1−t)] = (1+t²)/(5+t)`.
The corresponding FP8 scale lies within range on both operands. The
right operand has exact mean. Half the products have positive sign and
half negative, so the expected dot product is this same multiplier.
Subtracting the target `t` gives bias `(1−5t)/(5+t)`.

For lane rounding the smaller magnitude has neighbors `2(1+t)/3` and
`1+t` in units of `c`. Its two distances are `(1−5t)/3` and `2t`.
Summing the 64 independent contributions as above gives dot-product
MSE `t(1−5t)/(3·128)`. Dividing MS-EDEN's squared bias by that MSE
gives `384(1−5t)/(t(5+t)²)`. The numerator decreases and the positive
denominator increases, so the smallest lower bound on this interval is
at `t = 3/20`, where it still exceeds 24 in exact arithmetic.

Change only the right operand to `e₂` at `t=1/10`. Within a 16-entry
group the two MS-EDEN codes repeat every two positions, while the signs
of the rotated right operand reverse after each pair. Every group dot
cancels for every draw. MS-EDEN is exact, while independent lane rounding
again gives MSE 1/7680. Neither method minimizes error on both products.

On 4,096 CUDA draws per pair at `t=1/10`, MS-EDEN and lane gave MSE
0.009632 and 0.0001334 against `e₁`, and 0 and 0.0001288 against `e₂`.
At `t=3/20` the lane mean was 0.15027 but its measured MSE was 0.0001744
(SE 0.0000039), above the real-arithmetic prediction 0.00009766. In FP32
the quotient used by the covering scale can cross an E4M3 boundary. The
interval bound above applies to ideal scale arithmetic. Reproduce in
`experiments/rotate90_analytic` with `cargo test --release --locked quartet_two_coordinate_witness -- --ignored --nocapture`.

## Speed and cost

Each 128-entry chunk uses 128 random draws in the independently rounded SR
evaluator. Both Algorithm 1 and the shared-draw variant use 8 draws. The
variant still makes 128 FP4 rounding decisions. The timings below cover
the independently rounded evaluator and the original baselines.

The NumPy reference measured median **host CPU quantizer-stage** times on
4,096 chunks (7 repetitions): 40.94 ms for corrected SR, 40.71 ms for the
paper's SR, and 44.64 ms for MS-EDEN. These timings include NumPy allocation
and grid lookups; they exclude RHT, GEMM, transfers, and GPU kernels. They do
not predict Blackwell throughput. Packed NVFP4 kernel speed and training
loss for the shared-draw variant remain unmeasured.

## Reproduction

Check the projection identity, vector mean, entry MSE comparison, and
backward dot-product repair from the repository root.

```sh
LAKE_ARTIFACT_CACHE=false lake build Transformer.Quartet
```

The archived Gaussian measurements used this command.

```sh
python3 experiments/quartet_sr_evaluation/quartet_sr_evaluation.py \
  --samples 100000 --batch 4096 --repeats 7 \
  --json experiments/quartet_sr_evaluation/quartet_sr_evaluation.json
```

The script checks the FP4 SR moment at `0.75`, zero and underflowing groups,
FP8 representability and non-clipping of the corrected scales, and the
MS-EDEN `101/102` witness before printing the results. The output is stored
in [`quartet_sr_evaluation.json`](quartet_sr_evaluation.json). The script
needs only NumPy and predates the lab (`fb8d3dc51:python/README.md`).
