# Track units-and-waves: does the clock choose which characters a unit mixes?

## Question

In the two-layer network whose units multiply their inputs, local minima at half of the loss have the waves of the 48 squares in
the second layer, and in the first layer units that mix a Dirichlet character with its product with the Legendre symbol
(`joint_descent_ends_at_half_the_loss`). The waves of the squares cannot tell the two apart. So the set of the waves says which
characters one unit can hold. What does it say for any set, for a unit that serves the waves only in part, and does any of it
show in the recorded networks?

## The formula

A unit of the first layer is a product `f(a) g(b)`. Let `c(χ)` be the product of what `g` has of the character `χ` and what `f` has
of its best numerators, for sizes of `f` and `g` equal to 1. Then what the unit has of the wave `ψ(r a / b)` is, with 1 for the most
that is possible, `|Σ_χ χ(r) c(χ)|²`. Call its mean over the waves `r` of a set `W` the *service* of the unit. It is

`Σ_{χ, χ'} c(χ) c̄(χ') mean_W(χ / χ')`,  where `mean_W(θ)` is the mean of the character `θ` over `W`.

So two characters in one unit help each other as far as `mean_W(χ / χ')` is away from 0, and a pair `χ, χ L`, `L` the Legendre symbol,
as far as the squares and the other residues are uneven in `W`. For real weights the waves come as `r` and `-r`, the mean of every odd
character is 0, and a character comes with its conjugate, so that a unit with one of them has the service `½ (1 ± |mean_W(χ²)|)` at the
ends of its range.

## Design and predictions, before the weights were read

Known to me before: the number of waves of the ten recorded seeds (8 to 12, from the design of the track `clock-waves`), how many
characters hold 90% of `x` at `b` in three runs (7 to 23, `../../capri_milli_bases`), and the last line of each `train.log`.

**Networks.** The 19 runs of `runs/why/cohort` whose hidden pairs are at least 90% right after 160,000 updates: seeds 100, 106, 107, 108, 111, 112,
113, 115, 118, 119, 120, 122, 123, 124, 126, 127, 128, 130 and 131. The last weight file of each.

**Waves.** The scores' mean over all triples at each distance from the answer, less its value at 0 and its mean, in the 48 frequencies
`r ~ -r`. `W` are those with 5% or more of the power, as in `clock-waves`.

**Units.** The 384 units of the feed-forwards of blocks 1 to 3 at `b`; what block 4 writes at `b` is read by nothing. The function of a unit is
the mean of its activation over the pairs `(a, b)` with `a / b = x`, for `x ≠ 0`, and `p(k)` is the share of its variance in the character
`k ~ -k`, `k` from 1 to 48. The character 48 is the Legendre symbol, and `k` times it is `48 - k`. A unit counts with the part of the variance of the
stream that its function writes. These units are no products `f(a) g(b)`; for one that is, `p` is `|c(χ)|²` up to a factor.

**Readings and predictions.**

1. *The group.* The ratios of `W` generate all 96 residues in all 19 seeds. With 10 waves drawn evenly all lie in one coset of the squares once in 512.
2. *One character or the pair.* `single` is the mean over the units of the largest `p(k)`, `pair` that of the largest `p(k) + p(48 - k)`. The pair is compared with
   1,000 random pairings of the same 46 frequencies. By the theorem, with 1 true, nothing asks for this pair: `pair` is inside the middle 95% of the random pairings
   in at least 16 of 19 seeds.
3. *Parity.* The mean of `mean_W` is 0 for odd characters, so a unit that serves as much as it can holds characters of one parity. The mean over the units of
   the larger one of the shares of the even and of the odd `k`, against 1,000 random halvings of the 48. If the units followed the formula, this would be above 95% of the
   halvings in every seed. I expect that they do not: at most 6 of 19.
4. *Mixtures that the own clock rewards.* The mean of `|mean_W(k - k')| + |mean_W(k + k')|` over the pairs `k ≠ k'` in one unit, each with the weight `p(k) p(k')`. Computed with the clock of the own
   seed and with those of the 18 others: the mean rank of the own clock over the seeds, 0 for the lowest and 1 for the highest, is 0.5 by chance with a standard error of 0.07.
   If the units followed the formula it would be above 0.7. I expect 0.4 to 0.6.
5. *Characters that the own clock rewards.* The same for the mean of `|mean_W(2 k)|` with the weights `p(k)`. I expect 0.4 to 0.6 again.
6. *Service.* The service of a unit over `W`, computed from its whole table of `(a, b)` less its mean, as if it were a product. The mean over the units is below 0.1. A product unit
   with real weights that holds one character has 0.5 on average.

So I expect the group to be the whole one everywhere, and no trace of the formula in the units of these networks. A result above 0.7 in 4 or 5, or parity in most
seeds, would say that the formula reaches further than the networks it is proved for.

## The first reading: 19 seeds of the cohort

[`units_and_waves`](../units_and_waves) reads the weight files on the processor.

```sh
cd experiments/capri_milli_convergence/units_and_waves
export RUSTFLAGS="-C target-cpu=native"
cargo test --release
cargo run --release -- read THREADS FOLDER RUN/weights-160000.f32 ...
cargo run --release -- report FOLDER/*
```

| | Predicted | Found |
| --- | --- | --- |
| 1. the group | all residues in 19 of 19 | 19 of 19, with 4 to 9 waves |
| 2. the pair with the Legendre symbol | inside the middle 95% of the random pairings in 16 or more | in 16. But the mean rank is 0.73, where chance has 0.50 ± 0.07 |
| 3. parity above 95% of the halvings | in at most 6 | in 5. The mean rank is 0.70 |
| 4. mixtures, rank of the own clock | 0.4 to 0.6 | **0.68** |
| 5. characters, rank of the own clock | 0.4 to 0.6 | **0.68** |
| 6. service over the waves of the clock | below 0.1 | **0.12 to 1.06**, median 0.49 |

Predictions 4, 5 and 6 failed, and 2 holds in the letter only. The own clock ranks higher among the 19 than chance has it: if the clocks are dealt out to the networks
at random, a mean rank as high as that of 4 comes in 4 of 10,000 cases and one as high as that of 5 in 33. With every unit counted the same the ranks are 0.62 and
0.69 (74 and 16 of 10,000). Neither reaches the 0.7 that I had named for units that follow the formula.

So something links the characters of the units at `b` with the waves of the clock. I had not expected it, so it is a finding of a search in these 19 seeds until other seeds
have it too.

## The second reading, designed before it was made

**Networks.** The ten recorded seeds, 0 to 9, `runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500`, after the last update, 441,047. All their answers are right. None of their units had been read for this
track. The clocks of the ten and of the 19 are compared, so that the own clock is ranked among 28 others.

7. If the link is there, the mean ranks of the readings 4 and 5 are both 0.6 or more in the ten seeds (chance: 0.50 ± 0.09), and the mean rank of the pair with the Legendre symbol, among random
   pairings of the same parity, is 0.6 or more too. If two of the three are below 0.55, the first reading was luck.
8. *Which comes first?* The units after 40,000 updates of the 16 seeds of the 19 that have less than 2% of the hidden pairs right there, with the clocks of 160,000 (115, 120 and 122 have switched before). If
   the clock takes its waves so that they suit the units that are there, the ranks of 4 and 5 are 0.6 or more already. I expect less, 0.5 to 0.6: that the units change with the clock.
