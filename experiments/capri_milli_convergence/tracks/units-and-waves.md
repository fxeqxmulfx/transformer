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
