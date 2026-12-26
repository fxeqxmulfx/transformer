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

## The outcome of the second reading

`cargo run --release -- link UNITS... -- CLOCKS...` ranks the own clock of each network among all clocks of the call. The last column is what the own clock gives, over the mean of all
clocks of the call, its own included. `Chance` is the part of 100,000 random assignments of the clocks to the networks with a mean rank at least as high. It is not corrected for the number of readings.

| Units | Clocks | Reading | Mean rank | Chance | Own over mean |
| --- | --- | --- | --- | --- | --- |
| 19 seeds, 160,000 updates | the same 19 | 4. mixtures | 0.68 | 0.0004 | 1.11 |
| | | 5. characters | 0.68 | 0.003 | 1.15 |
| **ten seeds, 441,047 updates** | all 29 | 4. mixtures | **0.59** | 0.16 | 1.06 |
| | | 5. characters | **0.75** | 0.002 | 1.17 |
| | the same ten | 5. characters | 0.71 | 0.007 | 1.13 |
| **16 seeds, 40,000 updates** | all 29, at the end | 4. mixtures | **0.57** | 0.14 | 1.06 |
| | | 5. characters | **0.68** | 0.006 | 1.26 |
| | their own 16 | 5. characters | 0.65 | 0.013 | 1.23 |
| the same 16, 160,000 updates | all 29 | 5. characters | 0.67 | 0.007 | |

*Prediction 7* fails as it was written: the mixtures miss 0.6 by a little, and the mean rank of the pair with the Legendre symbol among pairings of the same parity is 0.52, which is chance.
So the excess of this pair in the 19 seeds did not come again, and neither did a clear link of the mixtures. One of the three links did, that of the single characters:
the units at `b` hold the characters `χ` for which `mean_W(χ²)` is large at the waves `W` of their own clock. In the ten seeds their own clock gives 1.13 times the mean of the ten and 1.17 times that of all 29.

*Prediction 8* fails too. The link of the characters is there after 40,000 updates, when less than 2% of the hidden pairs are right, and is not weaker than at the end. So it is no effect of the right answers.
Either the clock takes waves that suit the characters that are there, or both follow something earlier. This reading does not tell which. The 16 are among the 19 networks in which
the link was first found, so this is no independent repetition. The ten seeds are.

**Is that the formula?** The formula says that a unit with one real character serves the waves `W` with `½ (1 ± |mean_W(χ²)|)`, so the direction of the link is the one that it asks for. But it is a
correlation over 29 networks, its size is small, and an explanation by the additive waves that stand at `b` was not excluded: the control `Waves`, the mean of `|mean_W(χ)|²`, has the ranks 0.67 in the 19 seeds,
0.63 in the ten and 0.51 after 40,000 updates. At the end the own clock gives as much of an excess in it as in the characters, 1.25 times the mean in the 19 and 1.16 in the ten.

**Do the theorems say anything about these units?** They are about products of a function of `a` and one of `b`. A real product has over all 96 waves a mean service of at most a half, unless it holds the trivial character or the Legendre symbol
(`real_unit_of_all_waves`), and over the waves of a clock at most `(1 + blur) / 2`, unless it holds a character that these do not tell from its conjugate (`meanService_le_of_told`). A unit with `SiLU` can write a real function
of `a / b` such as `Re χ(a / b)` and have the mean service 1. That is one reason why prediction 6 failed. The means over the units of a network run from 0.01 to 1.06 at the waves of the 19 clocks and at the waves outside of them, and not all are
large: 0.12 in seed 128, 0.11 and 0.14 in the seeds 8 and 6 of the ten, 0.01 in seed 122 outside of its clock. So the mean service alone does not tell which units are products. The third reading measures it.
For units that are none the theorems say nothing, and could not: the function `ψ(a / b)` has the mean service 1 over all 96 waves and holds all characters evenly (`products_are_needed`).

**One clock on the squares.** Of the 29 clocks one has waves whose ratios generate the squares only: seed 2 of the ten, with 15, 17, 30 and 37, the only clock for which the theorems allow two characters in a unit.
There the pair with the Legendre symbol holds 0.356 of a unit, above each of the 1,000 random pairings of the same parity, whose mean is 0.321. No other of the ten seeds has that. Among the 19 seeds, 113
has it too, with a clock that generates everything. So this is one example that fits, looked for afterwards, and no test.

## The third reading, designed before it was made

A second reader of this track found two gaps. The theorems are about the network that multiplies its inputs, and neither a service nor an excess had been computed for a
trained network of that kind. And the units of the recorded networks were called no products without a measurement.

**Networks that the theorems are about.** [`joint_layers`](../joint_layers) trains them from random starts. Of these runs I know the errors and the numbers of units near one character of the seeds 0 to 23 ([`joint-layers`](joint-layers.md)),
and no service. New: the seeds 30 to 33, weight decay 0.01, starts of size 0.8, 6,000 steps, 97 units in the first layer and 97, 20 or 8 in the second.

```sh
cd experiments/capri_milli_convergence/joint_layers
cargo run --release -- served 97 97 SECOND_WIDTH 0.01 0.8 6000 30 31 32 33
```

The waves are those of the second layer. By `characters_of_layer` the *rest*, the mean share of a unit's denominators outside of its best class of characters, each unit with its path size, is at most
`4 excess / (paths (1 - blur))`.

9. *97 units in the second layer.* This bound is below 0.2 in 4 of 4, and the rest that is there below 0.05.
10. *20 units.* The blur is between 0.35 and 0.6. The bound is below 0.2 in at least 3 of 4, the rest below 0.05 in 4 of 4.
11. *8 units.* The ratios of the waves generate all residues in at least 3 of 4, and the blur is above 0.6. The bound says something, so is below 1, in at least 3 of 4.

**How near are the units at `b` to products?** For each unit of the 29 networks of the first two readings the share of the square of its table over `(a, b)`, less its mean, that the best product `f(a) g(b)` has: the largest singular value.
The same after the best sum of a function of `a` and one of `b` is taken away, which no wave sees. A unit counts as before. For a function of `a / b` alone the best product has half of the share of its largest character with its
conjugate, or all of that of the Legendre symbol. The mean of that share in a unit is 0.10 to 0.92 in the 19 seeds, so that I expect less than a half.

```sh
cd experiments/capri_milli_convergence/units_and_waves
cargo run --release -- products RUN/weights-160000.f32 ...
```

12. The mean share of the best product is at most 0.5 in 29 of 29 networks, and after the sums are taken away in at least 26.
13. Units of which one product has 90% or more have less than 5% of the weight in at least 25 of 29.

## The outcome of the third reading

**The trained networks that multiply their inputs.** One line for each seed, in the order 30, 31, 32, 33. All answers of all 12 networks are right.

| Units in the second layer | Waves | Blur | Rest at most, by the excess | Rest that is there | Least service of a large unit |
| --- | --- | --- | --- | --- | --- |
| 97 | 94, 92, 96, 94 | 0.021, 0.042, 0, 0.021 | 0.027, 0.014, 0.000, 0.036 | 0.005, 0.003, 0.000, 0.002 | 0.49, 0.57, 1.00, 0.11 |
| 20 | 20 each | 0.40, 0.40, 0.45, 0.43 | 0.071, 0.049, 0.012, 0.000 | 0.010, 0.006, 0.002, 0.000 | 0.51, 0.44, 0.62, 1.00 |
| 8 | 8, 7, 8, 8 | 0.59, 0.86, 0.88, 0.75 | 0.345, 1.482, 0.005, 1.535 | 0.022, 0.004, 0.000, 0.057 | 0.45, 0.03, 1.00, 0.15 |

Predictions 9 and 10 hold. Of 11 the group and the blur hold for all but one blur, 0.59, and the last part fails: with 8 units the bound says something for two seeds of four. So for these networks `characters_of_layer`
is no empty statement: it leaves at most 4% of the denominators outside of one character for each unit with 97 units in the second layer and at most 8% with 20, each unit with its path size. The rest that is there is about
five times smaller or less than that. The numbers of the table are those of the excess by the scores (see the fifth reading). With one reader for each wave, as this reading was first made, the bounds are larger by up to 0.011. In nine of the 12 networks a few units serve their waves badly and mix characters, and the mean over the units allows for them.

**The units at `b` of the recorded networks.** The last column is the part of the weight on units of which one product has 90% or more.

| | Function of `a / b` | Best product | Best product beside sums | On products |
| --- | --- | --- | --- | --- |
| Least and largest of the 29 networks | 0.04, 0.91 | 0.16, 0.94 | 0.12, 0.94 | 0.00, 0.81 |
| Median | 0.60 | 0.42 | 0.33 | 0.01 |

*Predictions 12 and 13 fail.* The mean share of the best product is above 0.5 in 10 of 29 networks and beside sums in 9, and 9 networks have 5% of the weight or more on units of which one product has 90%. In seed 123 this is
0.81 of the weight and in seed 6 of the ten 0.68. So it was wrong to say of all these units that they are no products. Most are not, and some networks have many that nearly are.

## The fourth reading, designed after the third

`real_unit_of_service` can be used on the best product of each unit. This is no statement on the unit itself, only as far as the product is the unit. A unit counts as before.

```sh
cargo run --release -- theorems FOLDER RUN/weights-160000.f32 ...
```

14. The theorem promises no more than there is, for each unit and for both sets of waves.
15. *All 48 waves.* The share that it promises to one character with its conjugate is at least 0.2 in the mean in at least 15 of 29 networks.
16. *The waves of the clock.* The service of the best product is above the blur for less than 0.2 of the weight in at least 25 of 29.

## The outcome of the fourth reading

The theorem promises no more than there is, for all units and both sets of waves, as it must (14). All numbers are means over the units of a network, for its best products.

| | Mean service | Weight with a service above the blur | Share promised to one character with its conjugate | Share that is there |
| --- | --- | --- | --- | --- |
| All 48 waves, least, median and largest of 29 | 0.01, 0.28, 0.73 | 1 | 0.00, 0.20, 0.75 | 0.15, 0.67, 0.88 |
| The waves of the clock | 0.03, 0.27, 0.74 | 0.00, 0.04, 0.81 | 0.00, 0.01, 0.60 | the same three |

15 holds by the least margin: the promised share is 0.2 or more in 15 of 29 networks, in one of them 0.200 to three digits. 16 fails by one network: the service is above the blur of the clock for 0.2 of the weight or more in the seeds 3, 6, 8 and 9 of the
ten and in seed 123, so in 5 and not in at most 4.

So the theorem can be used on the products in the recorded units, with a loss: in the median it promises 0.20 of the 0.67 that are there, and at the waves of the clock next to nothing in most networks, because so few waves blur the characters too much.

## The excess by the scores, and a fifth reading

The numbers of the third reading for the networks that multiply their inputs were made with one reader for each wave, the largest unit of the second layer that has it. So the excess depended on this choice, and for real weights, where three units of the second
layer share a wave and its mirror image, it could not be small. Now the theorems compare the path sizes with what the *scores* have of the waves (`delivered`), whatever the units of the second layer are. The waves are those of which the scores have at least half of
what the labels have. The table of the third reading is made anew with this, for the same networks, and no prediction changes its outcome.

New: real weights, which stay real. In trials modulo 13, with weight decay 0.01, 6,000 steps and the seeds 1 to 4, I saw all answers right, a bound of `real_pairs_of_layer` above 1 with 24 and 12 units, where not all waves came, and between 0.42 and 0.82 with 39 and
24 units, where all came. The rest that was there was 0.01 to 0.08. Predictions for the prime 97, 160 units in each layer, the seeds 40 to 43:

```sh
cargo run --release -- served-real 97 160 160 0.01 0.8 6000 40 41 42 43
```

17. All answers are right in at least 3 of 4, and the blur is at most 0.05.
18. The bound of `real_pairs_of_layer` is below 1 in at least 3 of 4, and the rest that is there below 0.1 in 4 of 4.

## The outcome of the fifth reading

One line for each seed with real weights modulo 97. All 903,264 answers are right in 4 of 4. The columns with `rest` and `service` are means over the units with at most ¼ of characters that agree with their conjugates, each with its path size. These have
0.99 of the paths.

| Seed | Error, of the empty network | Blur | Excess over the paths | Rest at most, by the excess | Rest that is there | Service, of at most |
| --- | --- | --- | --- | --- | --- | --- |
| 40 | 0.086 | 0.043 | 0.314 | 2.66 | 0.003 | 0.495 of 0.522 |
| 41 | 0.150 | 0 | 0.318 | 2.57 | 0.002 | 0.498 of 0.500 |
| 42 | 0.077 | 0 | 0.347 | 2.80 | 0.001 | 0.499 of 0.500 |
| 43 | 0.285 | 0 | 0.248 | 2.01 | 0.003 | 0.497 of 0.500 |

*Prediction 17* holds. *Prediction 18* fails in its first half: the bound is above 2 in all four, so `real_pairs_of_layer` says nothing about these networks. Its second half holds. So each unit serves the waves nearly as well as a real unit can, and
holds one character with its conjugate, but the layer wastes much of its path sizes: with units of these services about 0.71 of them could arrive in the scores, and 0.25 to 0.35 does not. The service of the units cannot be the reason. What is left are units that work against each other or are taken unevenly for what they have.

*Looked at afterwards, without a prediction:* these runs are not at an end, their errors are 8% to 28% of that of the empty network. Modulo 13, with 39 and 24 units and the seeds 1 to 4, training can go on for longer:

| Steps | Error, of the empty network | Excess over the paths | Rest at most, by the excess | Rest that is there |
| --- | --- | --- | --- | --- |
| 6,000 | 0.000, 0.041, 0.077, 0.000 | 0.090, 0.084, 0.045, 0.063 | 0.82, 0.79, 0.42, 0.58 | 0.044, 0.080, 0.034, 0.027 |
| 60,000 | 0.000, 0.000, 0.077, 0.000 | 0.007, 0.025, 0.000, 0.010 | 0.065, 0.229, 0.000, 0.096 | 0.000, 0.018, 0.000, 0.000 |
| 200,000 | 0.000, 0.000, 0.077, 0.000 | 0.007, 0.010, 0.000, 0.010 | 0.061, 0.094, 0.000, 0.095 | 0.000 in all |

There the excess falls to about a hundredth or less, and the theorem leaves at most a tenth of the denominators outside of a character and its conjugate. Whether it falls so far modulo 97 was not seen.

## What is proved

All in [`src/Transformer/TwoBases/SelfFound`](../../../src/Transformer/TwoBases/SelfFound), for the network that multiplies its inputs, one unit `f(a) g(b)` with complex values and any nonempty set `W` of nonzero waves modulo 97.
`blur W` is the largest `|mean_W(χ)|` of a character that is not constant on `W`. It is below 1. It speaks only of characters that differ at some ratio of `W`: for one wave it is 0, and one wave tells no two characters apart.

| Theorem | Says |
| --- | --- |
| `service_eq` | The service at the wave `r` is `|Σ χ(r) c(χ)|²` |
| `exists_class_of_service` | If the mean service over `W` is at least the blur, characters that agree at all ratios of `W` hold the share `((service - blur) / (1 - blur))²` or more of `g`, and of `f` in their best numerators |
| `characters_of_near_service` | With a mean service of `1 - error`, all but `2 error / (1 - blur)` of `g` |
| `exists_full_service_iff` | Numerators that serve all of `W` with 1 exist for `g` exactly if the characters in `g` agree at all ratios of `W` |
| `one_character_of_service`, `ratioGroup_eq_top` | One character, if the ratios generate all residues; more than 48 waves do |
| `two_characters_of_service`, `squares_need_two` | For the squares `χ` and `χ L` together have the share `service²`, and one of them may have only a half |
| `equal_service_is_not_enough` | A unit that is 1 at one pair `(a, b)` serves all waves equally, by 1/97, and holds all 96 characters evenly |
| `real_unit_of_service`, `real_unit_of_all_waves` | With real values: the characters agree with their own conjugates at the ratios, or `(service - blur) / (1 - blur) ≤ ½` and a class and its conjugate share the unit |
| `meanService_le_of_told`, `sampleReal_reaches` | A real unit whose characters the waves tell from their conjugates has at most the service `(1 + blur) / 2`. Four waves with the blur ½ and a unit that serves each of them with ¾ reach this |
| `characters_of_layer` | From the weights, without a hypothesis on the service: the rests outside of the classes, each times the path size of its unit, add up to at most `4 excess / (1 - blur)`. The excess is what the path sizes of the layer have over the least that deliver as much |
| `real_pairs_of_layer` | The same for real weights, with the most that a real unit can serve in the excess, `8` in place of `4`, a class with its conjugate, and only for units with at most ¼ of characters that agree with their conjugates |
| `excess_shared` | At the networks `sharedNetwork` of `EndsMinimum` the excess is 0 |
| `characters_of_shared` | Each unit of these networks holds only characters that agree at the ratios. This follows from their construction |
| `products_are_needed` | A function of `a` and `b` that is no product can have the mean service 1 over all waves and hold all characters evenly |

`characters_of_layer` is empty for real weights if the waves tell the characters of the units from their conjugates: the excess is too large there. The excess depends on the weights by the path sizes only: `delivered` is computed from the scores.
If it is 0, the second layer takes each unit with one modulus for all waves (`takes_alike_of_no_excess`).

The question that this track was given asked about a unit that serves its waves *equally* well. That is not enough, as `equal_service_is_not_enough` shows: it has to serve them *well*.

## The end with the squares and the constant wave

`joint_descent_ends_at_half_the_loss` gives ends at 4656 · 49 = 228,144. With the constant wave besides the 48 squares the loss without weight decay is 4656 · 48 = 223,488, just below a half. It needs one unit more
in each layer, with constant functions. Is it a local minimum? This is not proved. In runs it behaved as one, at 97 with one weight decay only:

```sh
cd experiments/capri_milli_convergence/joint_layers
cargo run --release -- half constant 7 1 3000 4
cargo run --release -- half constant 97 50 4000 1
```

The program goes down to the critical point next to this network, looks for the smallest second derivative there, and moves all weights by random steps of the lengths 0.1, 0.3, 1 and 3 before it goes down again.

| Prime | Weight decay | Loss at the critical point | Smallest second derivative found, beside the largest | Runs that came back to the same loss |
| --- | --- | --- | --- | --- |
| 5 | 0.05 and 0.5 | 20.869 and 28.625 | 0.0007 of 72, 0.0001 of 71 | 32 of 32 |
| 7 | 0.1 and 1 | 65.671 and 89.487 | 0.0005 of 135, 0.00001 of 131 | 32 of 32 |
| 13 | 0.3 and 3 | 485.857 and 645.038 | 0.002 of 402, 0.0001 of 391 | 32 of 32 |
| 17 | 5 | 1506.777 | 0.00004 of 620 | 16 of 16 |
| 97 | 50 | 265,561.920 | 0.00007 of 11,945, after 4,000 steps | 4 of 4, their answers were not counted |

No negative second derivative was found and no run ended lower. At the small primes the program counts the right answers at the end of each run, and all are right. All second derivatives of the
symmetries are 0, so a smallest one near 0 is what a minimum has here. The power iteration comes from above and proves nothing, and the widths have no room beside the network.

**What holds the constant unit.** It is larger than the others: without weight decay its functions have the square `9312^(1/6) = 4.59`, those of the 96 others `4656^(1/6) / √2 = 2.89`. If it writes a little to the channel of a wave and
turns its numerators a little to that wave, the wave gains up to `√(4.59 / 2.89) = 1.26` times what the weight decay asks for both moves. So these two moves alone would pay. They leave errors, for the reader of the wave then sees a constant and that of the
constant sees the wave. But the unit with the trivial character has the same function of `b`, and can take both errors away if it turns towards the constant unit. This exchange changes no score to first order. It costs weight decay after all, though little.
By hand, to second order and for a small decay: let `F` be the size of the three functions of the constant unit and `x F` that of the trivial one, `x² = 2.89 / 4.59 = 2^(-2/3)`. Move the numerators and the writes of the trivial unit by `t` along those of the constant one,
and those of the constant unit by `-x² t` along those of the trivial one. The mixed terms `x F · x F · t` and `-F · F · x² t` cancel. The constant unit has the product `F³`, and gets `x F t²` more from the trivial one, the share `x t² / F²`. The trivial unit
has `x³ F³` and gets `F x⁴ t²`, the same share. Each unit may shrink until its product is back, which takes `2/3` of this share off the squares of its functions, `3 F²` and `3 x² F²`: together `2 (x + x³) t²`. The moves cost `2 (1 + x⁴) t²`. What is left,
`2 (1 + x⁴ - x - x³) t² = 2 (1 - x)(1 - x³) t²`, is above 0, and over the squared length of the move it makes a second derivative of `1 - (x + x³) / (1 + x⁴) = 0.074` times the decay. A test of `half.rs` finds the same number modulo 7.

**Why this is not proved.** `exists_sharedNetwork_minimum` bounds the weights of the first layer by the volume of its tables over the 96 denominators. This volume does not see a 97th unit, and the lower bound `le_jointLoss_of_waves` leaves out
the errors that tie the constant unit to the others. A proof would have to carry these errors along, and to get by with the 7% of the weight decay that the exchange leaves, for all mixtures of the characters. That is a new argument and not an instance of the old one.

## Open

- Is the end with the squares and the constant wave a local minimum, and are there others with units of more than one character below it?
- Why do the characters at `b` go with the waves of the own clock before the answers are right? A test would set the waves: train on from one network with the readout of another clock, and see whether the characters follow.
- Do networks with real weights end with a small `realExcess` modulo 97, as they do modulo 13? And why does the service of the units come long before the excess is gone?
- The theorems are about products `f(a) g(b)`. For units that write a real function of `a / b` the service formula stays, but the moduli of the holdings no longer add up to at most 1, and
  no bound of this kind can hold (`products_are_needed`). What a unit with `SiLU` can hold needs another idea.
