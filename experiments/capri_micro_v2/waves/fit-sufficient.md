# What in the start is enough to keep the winners?

Track *fit-sufficient* of S16. Code: `src/race_causes/sufficient.rs`, command `causes sufficient`.

## Question

The first weights decide about half of who wins. The powers of the 48 waves in the number table are one part of that. The rest was called "the fit" of the
table, `Up` and `Down`, and no track says what it is. Here the start is taken apart by arms: each keeps exactly one thing of the start, draws the rest anew from the
same Gaussian law, and trains on the same half with the same batches. What keeps the winners is enough.

## Answer

- **No single thing in the start is enough.** With the 48 row powers made equal and the whole table for training, where the start alone decides (a new batch order leaves 0.93 of the order of the final
  strengths and 0.88 of the winners), no one kind of thing keeps half of that: the table alone keeps 0; the table and every size a unit reads 0.23; these and the map `Down·Up` 0.44 (winners 0.01, 0.14, 0.33).
- **What can be named:** the sizes (0.23) and the linear map from what the units read to what they write (0.21 ± 0.03 more). The clock's own term, the drive `Σ_i u v w` at the start, adds 0.00 ± 0.04.
- **Not one unit and not one wave.** What each unit reads of each wave, sizes and phase sums together, keeps 0.20 (on a half, where the most is 0.92); all sums of two and three readings of one wave 0.30, and three readings of *four different* waves do as well as
  three of one. The units that read a winner best at the start are worth no more than others.
- **The rest, a fifth to a half of the choice, is in no part by itself.** It is there only when table, `Up` and `Down` are the drawn ones together. Every wave feels the others: a new plane for one of the 47 waves changes a quarter of
  the winners, a new direction for the constant of the rows, 1% of their power and no wave at all, more than a third. A new row for the number 0 changes none.

## What can be kept apart (derived)

Write `e_k` for the wave `k` of the normalized rows (two vectors of 128 channels, cosine and sine), and `u_ik = Up_i·e_k`, `v_ik = Up_i·J e_k`, `w_ik = Down_i·e_k` for the readings.

1. **Operations that do not leave the Gaussian law.** Let `Q` be a random orthogonal matrix.
   - *Channels*: rows, `Up` and `Down` all turned by one `Q` that commutes with `J`. The logits, the loss and gradient flow do not change at all. Only Adam, which
     treats each weight apart, can see it.
   - *Rows turned*: the rows alone by any `Q`. Every power and every inner product of two rows stays; the readings are redrawn.
   - *Units mixed together*: `Up → Q Up`, `Down → Q Down`, `Q` acting on the 128 units. `UpᵀUp`, `DownᵀDown` and `DownᵀUp` stay. So for every wave the sums over the units
     `Σ|u_ik|²`, `Σ|v_ik|²`, `Σ|w_ik|²` and `Σ u_ik conj w_ik` (its real part is the *copy* `C_k`) stay to the last digit, and the odd part of the block, `h/2` to first order, is the same map.
     Which unit reads what, every `A B C` and the drive `Σ A B C cos(φ_u − φ_v − φ_w)/8` are redrawn.
   - *Units mixed apart*: two different `Q`. The three sums of squares stay, the copy goes too.
   - *Signs*: the activation is `f = odd + even`. `Up_i → −Up_i` turns round the odd part of unit `i` and leaves the even one, with the clock's term `u v w`; `Down_i → −Down_i` turns round both;
     the two together turn round the even part only. All amplitudes stay. Half of the units, drawn at random, get the sign.
2. **Readings and rows are not free of each other.** A unit has 128 weights in `Up_i`, while its `u_i` and `v_i` on 97 rows are 194 numbers. So the readings of one table can
   be had with other rows only if these span the same 64 of the 97 complex directions, that is `R' = R M` with `M` commuting with `J`, and to give the inner products of the rows a new draw (relative
   size `1/√64` each) `M M*` would need eigenvalues `1 ± 2`, below 0. Arm (c) can therefore not be had exactly. It is had by least squares, and the arm says how well.

## Arms

`equal`: all first tables have their powers 1 to 47 made equal first (48 gets half, its expected share), so what is left is the fit alone. Its reference is the
network trained from that whole start. `natural`: as drawn; reference: the shared runs. Starts 1001 on, each with its own half and batches.

| letter of the task | arm | kept | drawn anew |
|---|---|---|---|
| ceiling | `order`, `half` | all weights | the batch order; the half |
| control | `channels` | all that gradient flow sees | the numbers themselves |
| a | `powers` | 48 powers | the rest |
| b | `rows-turned` | all inner products of the rows | what the units read |
| | `table`, `units`, `table-and-up`, `table-and-down` | these matrices | the others |
| | `mixed-together`, `mixed-apart` | sums over the units, see above | what each unit reads |
| | `up-signs`, `down-signs`, `both-signs` | table, amplitudes, and the even part / none / the odd part | the other part's sign |
| | `totals`, `totals-and-copies` | 48 powers and 48 × 3 sums of squares (and 48 copies), nothing else | the rest, table too |
| c | `readings` | the readings, by least squares, 48 powers | the rows |
| d | `amplitudes` | table, `A`, `B`, `C` of each unit at each frequency | phases |
| e | `phase-sums` | table, `φ_u − φ_v − φ_w` of each unit at each frequency, by least squares | amplitudes, single phases |
| f | `own-units`, `other-units`, `random-units` | table and the units whose largest `A B C` is at a winner, all others, or as many drawn at random | the other units |
| g | `moved-waves` | everything, but each winner changes its wave (rows and readings) with a random loser | the names |
| g | `moved-readings` | the rows; `Up` and `Down` read each winner as they read a random loser, and the reverse | |
| | `labels` | everything, but the waves 1 to 47 get each other's names at random | the names |

*Overlap*: correlation over the 48 frequencies of the indicators of winning (5% of the units' strength at 300 epochs). *Agreement*: correlation of the shares of the rows' power at 300 epochs. Beside each
the same number for other starts (chance).

## Predictions, written before any network was trained

The guess: most of the fit is in sums over the units and not in single units, because a wave's first pace is a sum over 128 units (`equations`, `ideal`) and the
first gradient acts through the copy `C_k` (`prediction`).

| arm | `equal` | `natural` |
|---|---|---|
| `order` | 0.80 (0.70 to 0.90) | 0.85 known |
| `half` | 0.45 | 0.53 known |
| `channels` | 0.80, as `order`: Adam's axes do not matter | 0.85 |
| `powers` | 0 by construction | 0.15 (0.08 to 0.22) |
| `rows-turned` | 0.05 | 0.22, as the table alone |
| `table` | 0.08 | 0.24 known |
| `units` | 0.00 ± 0.05 | 0.00 known |
| `table-and-up`, `table-and-down` | 0.20 each | 0.31, 0.27 known |
| `mixed-together` | 0.45 | 0.55 |
| `mixed-apart` | 0.25 | 0.40 |
| `up-signs` (even part kept) | 0.30 | 0.45 |
| `both-signs` (odd part kept) | 0.50 | 0.60 |
| `down-signs` (neither) | 0.25 | 0.40 |
| `totals` | 0.18 | |
| `totals-and-copies` | 0.35 | |
| `readings` | 0.40 | |
| `amplitudes` | 0.25 | |
| `phase-sums` | 0.10 | |
| `own-units` against `random-units` | 0.25 against 0.15 | |
| `other-units` | 0.50 | |
| `labels` | 0.40, as `half` | 0.45 |
| `moved-waves` | half of the losers that got a winner's wave win, 15% of the winners stay | |
| `moved-readings` | 40% of the losers win, 25% of the winners stay | |

Added after `mixed-together` and `mixed-apart` were read in `natural` (0.39 and 0.38, 16 starts each: the second as foretold, the first far below) and nothing of `equal`:

- `amplitudes-and-sums`: table, `A`, `B`, `C` *and* `φ_u − φ_v − φ_w` of every unit at every frequency kept, the single phases drawn anew. This is all that the term `u v w` of
  each unit says about one wave at a time. If the choice is made by each wave for itself, through `Σ A B C cos(...)` and the way that sum grows, this arm keeps nearly all that can be kept: 0.55 in `equal` (0.45 to 0.65).
- As mixing the units costs more than I thought, single units matter: I now expect `up-signs` (the even part kept) at 0.5 and not 0.3, and above `both-signs` (the odd part kept).

### The second ladder: which moment of the units (written after a restart; read so far: `mixed-*` in `natural`; `order`, `table`, `mixed-apart`, `both-signs`, `other-units` and 3 networks of `up-signs` in `equal`)

Seen in `equal`: `order` 0.81, `table` −0.03 ± 0.04, `mixed-apart` 0.08 ± 0.05, `both-signs` 0.27 ± 0.07, `up-signs` 0.04 (3 networks), `other-units` 0.41 ± 0.05.

The network does not see the order of its units. So all that a start says through them is a cloud of 128 points `z_i = (Up_i, Down_i)` in 256 dimensions, that is its moments:
the sums over the units of products of two weights, of three, and so on. (The activation has `f(0) = 0`, so the sum of the points themselves never enters alone.) The odd half of the activation,
`h/2`, needs only the products of two; the clock, `h²/4`, those of three. The arms above are steps of this ladder:

| arm | what stays |
|---|---|
| `mixed-apart` | products of two inside `Up` and inside `Down` |
| `mixed-together` | all products of two, `Σ_i z_i z_iᵀ`, to the last digit; nothing else |
| `both-signs` | all products of an even number of weights; the odd ones are drawn anew |
| `up-signs` | products even in `Up`; among those of two the map `Up → Down` is lost, among those of three the drive `u v w` stays |

New arms (`src/race_causes/sufficient/moments.rs`). *Readings of one wave*: the eight numbers a unit reads along its cosine and sine, plain and through `J`, with `Up_i` and with `Down_i`.

| arm | what stays |
|---|---|
| `seconds-own` | table; fresh matrices moved until all products of two readings of *one wave* (36 a wave) are summed over the units as in the start: each wave by itself, no relation between waves |
| `moments-own` | the same with the products of three as well (120 a wave more) |
| `together-and-thirds` | table, all products of two weights, and the 120 products of three readings of each wave; the mixing matrix is moved until they fit |
| `together-and-thirds-across` | control: as many products of three, but each of readings from four different waves |

Expected in `equal`:

- `mixed-together`: my 0.45 stands, but I now think 0.25, close to `both-signs`.
- `seconds-own` 0.20: a little less than `mixed-together`, as the waves overlap by a tenth.
- `together-and-thirds` 0.45, `moments-own` 0.35, `together-and-thirds-across` within 0.05 of `mixed-together`. If instead the thirds of each wave add nothing, the rest of the fit is in products of four and more, or
  in products of three that join different waves, and no sum over the units about a wave by itself is enough.

### Without a half, and one wave at a time (written before any of these was trained)

Read since: in `equal`, `half` 0.37 ± 0.06, `labels` 0.26 ± 0.06, `moved-waves` (13 of 74 winners stay, 29 of 74 losers with a winner's wave win), `moved-readings` 0.08 ± 0.05 (13 of 74 and 13 of 74).

- *Frame `equal-all`*: the even starts, trained on all 9312 cells. An arm that shares its half with the whole start is helped by it only where both start and half are the same (`half` 0.37 against
  `order` 0.81), so what an arm keeps on a half mixes the start with what the half makes of it. On the whole table the start is all there is, and an overlap is the share of the choice that the kept part fixes, no more.
  Expected: `order` 0.85, `table` 0.03, `mixed-apart` 0.12, `mixed-together` 0.40, `both-signs` 0.45, `up-signs` 0.10, `together-and-thirds` 0.60, `moments-own` 0.50,
  `together-and-thirds-across` as `mixed-together`.
- *One wave*. `moved-readings` turns six pairs of waves at once, that is 48 of the 128 channels of every unit, and so spoils what the units read at the other waves by a third; it says little. So one winner and one loser,
  drawn at random, change places: `one-wave` (its plane in the table with all that is read of it), `one-readings` (only what `Up` and `Down` read along the two planes), `one-plane` (only the planes: the
  units still read at each name what they read before). Expected: the loser wins in 40% (`one-wave`), 30% (`one-readings`), 12% (`one-plane`, chance 12%); the winner stays in 15%, 25%, 60%.
  If the readings carry the fit, `one-readings` is like `one-wave`. If the wave's place among the other rows does, `one-plane` is.

### The constant (written before `mixed-together` in `equal` and any network of `equal-all` was read)

Read since, in `equal`, overlap: `together-and-thirds` 0.30 ± 0.05, `together-and-thirds-across` 0.23 ± 0.05, `moments-own` 0.14 ± 0.05, `seconds-own` 0.10 ± 0.05, `totals-and-copies` 0.20 ± 0.05,
`readings` 0.20 ± 0.05, `amplitudes` 0.10 ± 0.05, `phase-sums` 0.04 ± 0.04. So the products of three readings of a wave add little, against my forecast, and what one unit reads of one wave is not what keeps the winners.

A candidate for the rest that is no wave at all: the constant `m` of the rows. It holds 1% of their power at the start, 5% after 8 epochs, half after 45 (`prediction`), and it grows along itself, so the
start draws its direction. Every unit then works around its own bias `Up_i·(m + J m)`, and the slope and the curvature of the activation there weigh what the unit does for each wave.

- `other-mean`: everything kept but the direction of `m`. Expected overlap in `equal` 0.45 (0.81 if the constant does not matter).
- `other-zero`: everything kept but the row of the number 0, which is no wave either. Expected 0.70.
- `together-and-mean`: table, all products of two, and the products of two readings of a wave with the bias of the unit (and with `Down_i·(m + J m)`), 72 a wave. Expected 0.10 above `mixed-together`.

### Units by who they belong to (written before `own-units` and `random-others` were trained)

Read since, in `equal`: `mixed-together` 0.29 ± 0.04, `amplitudes-and-sums` 0.10 ± 0.05 (forecast 0.55), `up-signs` 0.18 ± 0.06, `random-units` 0.17 ± 0.06. `random-units` keeps 13% of the units, drawn at random, and
`other-units` (0.41) the 87% that are not strongest at a winner; each lacks its control, so `random-others` keeps 87% drawn at random. Expected: `own-units` 0.22, not told from `random-units`; `random-others` 0.50, a little above `other-units`.
If a winner won through the units that read it best at the start, `own-units` would be far above `random-units` and `other-units` near it.

### Parity, and what an overlap means (written before `up-signs`, `down-signs`, `each-signs`, `other-mean`, `together-and-mean` were read in `equal-all`)

Read in `equal-all`: `order` 0.89 ± 0.03, `both-signs` 0.36 ± 0.06, `mixed-together` 0.26 ± 0.08, `together-and-thirds` 0.17 ± 0.04, its control 0.20 ± 0.05, `seconds-own` 0.15 ± 0.05, `table` 0.01 ± 0.05; `mixed-apart` 0.17 (5 networks).

An overlap of winners understates what is shared. Let every wave have a hidden score, normal over the waves, and let the 13% with the highest win. Two networks whose scores correlate by `ρ` have the overlap (derived, bivariate normal):
ρ = 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95 give 0.14, 0.27, 0.34, 0.43, 0.53, 0.67, 0.76. If the score is a *sum* of a part that an arm keeps and one that it redraws, `ρ` is the share of its variance in the
kept part. So 0.89 is ρ 0.98, 0.36 is 0.62, 0.26 is 0.49, 0.15 is 0.32.

Whether the score is a sum can be tested by signs. A sum over the units of products of weights is even or odd in `Up`, and even or odd in `Down`: four classes. `both-signs` keeps (even, even) and (odd, odd), `up-signs` (even, even) and
(even, odd), `down-signs` (even, even) and (odd, even), and a new arm `each-signs`, the signs of `Up_i` and of `Down_i` drawn apart, (even, even) alone. For a sum
`ρ(both) + ρ(up) + ρ(down) − 2 ρ(each) = ρ(order) = 0.98`. If the classes act only together it is well below. Expected: overlap `up-signs` 0.28, `down-signs` 0.22, `each-signs` 0.16, so ρ 0.62 + 0.52 + 0.43 − 2 · 0.34 = 0.9.
`other-mean` and `together-and-mean` are expected in `equal-all` as in `equal`: 0.45, and 0.10 above `mixed-together`.

Written after three networks of `other-mean` in `equal-all` had been seen (the logarithms of the final strengths of the 47 waves correlate with those of the whole start by 0.67, `order` 0.94): its two controls.
`other-wave` draws the plane of one wave of the 47 anew, which is twice the power of the constant, and `other-zero` the row of 0. If the constant is special, both stay near `order`: expected 0.85 each. If any
small change of the table does as much, they are at 0.67 too.

### After the review: what a level means, and four scales (written before any of these was trained)

Read before: all of the author's and the reviewer's networks. The reviewer asked for a scale: what does a level of 0.2 mean?

*A level is a share of variance (derived).* Let `Z_k` be the outcome of a network at wave `k`, standardized over its waves (mean 0, variance 1): the logarithm of the final strength, or the indicator of winning. `Z` is a function of the
start `X`, for given batches. An arm keeps `K` and draws the rest from the law it has given `K`, so `X` and `X'` are independent given `K`, and the expected order is `E mean_k Z_k(X) Z_k(X') = E mean_k (E[Z_k | K])²`: the share of the
variance of the outcome that `K` explains, the most that any prediction from `K` can reach. No hidden score and no calibration is needed; a level of 0.44 is a predictor that correlates with the outcome by 0.66. This is exact for the signs, `mixed-*`, `channels`,
`rows-turned`, `table`, `table-and-*`, shares of the units and the blends below; for the arms made by least squares (`amplitudes`, `readings`, sums of three) and for the units chosen by their owner it is not. Consequences:

- *Units.* With the table kept, the 128 units are independent. If `b_d` is the share of the outcome in terms that need `d` units at once (Hoeffding), a random share `s` of the units keeps `Σ b_d s^d`.
- *Parity.* Each unit has its own signs. A term joins some units, each through a function of one of four kinds. `both`, `up` and `down` keep the terms whose units are all of the even kind or of their one odd kind. So `1 − (both + up + down − 2 each)`
  is the share in terms that join units of *different* odd kinds. Such a term has two units or more, so this says that units act jointly and nothing about a bond between "the map" and "the drive".
- *Degree.* With the table kept, `Up` and `Down` are 32768 independent normal numbers. Replace each by `t` of itself and `√(1 − t²)` of a fresh one: the order is `ρ(t) = Σ a_d t^d`, `a_d ≥ 0` the share of the outcome in products of `d` weights (Hermite). So all
  products of up to `m` weights, over all units and waves, hold at most `ρ(t)/t^m`, and the mean degree is at least `(1 − ρ(t))/(1 − t)`. `ρ(−1)` is the even share less the odd one.
- *Matrices.* Table, `Up` and `Down` are independent. The share that is in none of (table, `Up`), (table, `Down`), (`Up`, `Down`) is `1 − ρ(table-and-up) − ρ(table-and-down) − ρ(units) + ρ(table) + …` (singles, each near 0).

Expected on the whole table, equal powers, in the order:

| arm | expected | why |
|---|---|---|
| `blend-99`, `-95`, `-85`, `-70`, `-50` (16 starts) | 0.83, 0.65, 0.40, 0.18, 0.05 | 0.99 changes the readings by 2%, as `noise` in the rows does (0.83) |
| `negated` | +0.1 | products of an even number that are even at every unit hold 0.44, so it is at least −0.12 |
| `table-and-up`, `table-and-down` (16 starts) | 0.10, 0.08 | so four fifths need all three matrices |
| `up-signs` less `each-signs`, my signs, starts 1025 to 1048 | +0.10 | the reviewer's +0.14 and my first +0.005 have the mean +0.097 ± 0.026 |
| `units-32`, `-64`, `-96`, starts 1013 to 1024 | 0.15, 0.30, 0.55 | the reviewer's 0.23, 0.25, 0.55 |
| `noise` less `other-mean`, `noise` less `other-wave`, starts 1013 to 1024 | +0.10, +0.02 | as the reviewer's |

### A race behind a simple score? (written after the blends and `negated` were read, before `table-and-up`, `table-and-down`, the second dozen of `units-*` and the new `up-signs`, `each-signs`)

Read: `blend-99` to `-50` 0.847 ± 0.018, 0.627 ± 0.038, 0.397 ± 0.030, 0.234 ± 0.039, 0.120 ± 0.038; `negated` 0.283 ± 0.032. The loss grows as the root of the change, `1 − ρ ≈ 1.5 √(1 − t)`, as it does for a function with a
jump. A model made after the fact: each wave has a hidden normal score, and the outcome says little more than on which side of a line the score lies. Then `ρ = (2/π) asin ρ_S` (arcsine law), `ρ_S` the correlation of the
scores. A score of products of *three* weights, `ρ_S = t³`, gives 0.845, 0.656, 0.421, 0.223, 0.080 (χ² 2.4 for 4 free); of two 0.873, 0.717, 0.514, … and of four 0.821, 0.606, 0.350, 0.154, 0.040 fit badly (χ² above 13). `negated` says that the
score is not odd: `ρ_S(−1) = sin(0.283 π/2) = 0.43`, so about 0.7 of it is even, and three can only be a mean of twos, threes and fours.

What it foretells, if the score is moreover a *sum over the units*: `units-32`, `-64`, `-96` 0.161, 0.333, 0.540 (first dozen 0.229 ± 0.041, 0.251 ± 0.051, 0.549 ± 0.034).

### The drive's class, a third drawing of the signs (written before it was trained)

Read: `up-signs` less `each-signs` in the order is +0.024 ± 0.029 with my signs (48 starts, 1001 to 1048) and +0.141 ± 0.029 with the reviewer's (44 drawings), 2.9 errors apart. His signs are sound (64.5 of 128 turned, two starts agree by 0.001). His law is
a coin for each unit, mine turns exactly 64. By the identity above that can matter by 1/127 at most, so I take the gap for chance. `up-coins` and `each-coins` are his law in my code, starts 1001 to 1024: expected +0.08 (the mean of all); at +0.14 the law would matter against the identity.

# Results

Two measures, network by network against the whole start: the *overlap* of the winners (correlation of the indicators), and the *order*: the correlation of the logarithms of the final strengths `Σ_i A B C` over the waves 1 to 47,
which has no threshold and leaves out 48. Means ± standard errors; other starts give 0.00 to 0.05 and −0.03 to 0.03. Six whole starts trained on the card and on the processor have the same winners and the order 1.000.

## The ladder

| kept (all have the table, unless said) | arm | half, 12 starts: overlap | order | whole table: starts | overlap | order |
|---|---|---|---|---|---|---|
| all weights, new batch order | `order` | 0.81 ± 0.03 | 0.92 ± 0.01 | 24 | 0.88 ± 0.02 | 0.93 ± 0.01 |
| all that gradient flow sees; new axes for Adam | `channels` | 0.62 ± 0.06 | 0.83 ± 0.02 | | | |
| all weights, another half | `half` | 0.37 ± 0.06 | 0.50 ± 0.05 | | | |
| all products of an even number of weights | `both-signs` | 0.27 ± 0.07 | 0.47 ± 0.05 | 24 | **0.33 ± 0.04** | **0.44 ± 0.03** |
| products even in `Up`: the sizes, and the drive's class | `up-signs` | 0.18 ± 0.06 | 0.29 ± 0.04 | 24 | 0.19 ± 0.03 | 0.24 ± 0.02 |
| products even in `Down` | `down-signs` | | | 24 | 0.20 ± 0.04 | 0.27 ± 0.03 |
| products even in both, the sizes `A`, `B`, `C` among them | `each-signs` | | | 24 | 0.14 ± 0.04 | 0.23 ± 0.03 |
| all products of two weights | `mixed-together` | 0.29 ± 0.04 | 0.31 ± 0.04 | 24 | 0.25 ± 0.04 | 0.28 ± 0.04 |
| the same, and three readings of a wave | `together-and-thirds` | 0.30 ± 0.05 | 0.36 ± 0.04 | 12 | 0.17 ± 0.04 | 0.30 ± 0.03 |
| the same, and three readings of four waves (control) | `…-across` | 0.23 ± 0.05 | 0.32 ± 0.05 | 24 | 0.18 ± 0.03 | 0.30 ± 0.03 |
| the same, and two readings of a wave with the bias | `together-and-mean` | | | 24 | 0.28 ± 0.03 | 0.32 ± 0.03 |
| products of two, inside `Up` and inside `Down` | `mixed-apart` | 0.08 ± 0.05 | 0.21 ± 0.05 | 12 | 0.16 ± 0.05 | 0.14 ± 0.04 |
| products of two readings of one wave | `seconds-own` | 0.10 ± 0.05 | 0.20 ± 0.04 | 12 | 0.15 ± 0.05 | 0.16 ± 0.04 |
| of two and of three readings of one wave | `moments-own` | 0.14 ± 0.05 | 0.30 ± 0.04 | | | |
| 48 × 3 sums of squares and 48 copies, *new table* | `totals-and-copies` | 0.20 ± 0.05 | 0.18 ± 0.06 | | | |
| `A`, `B`, `C` of each unit at each wave | `amplitudes` | 0.10 ± 0.05 | 0.15 ± 0.05 | | | |
| the same and the phase sums | `amplitudes-and-sums` | 0.10 ± 0.04 | 0.20 ± 0.03 | | | |
| the phase sums | `phase-sums` | 0.04 ± 0.04 | 0.06 ± 0.04 | | | |
| the readings (0.81 of them, by least squares), *new table* | `readings` | 0.20 ± 0.05 | 0.20 ± 0.03 | | | |
| the table | `table` | −0.03 ± 0.04 | 0.02 ± 0.04 | 12 | 0.01 ± 0.05 | −0.01 ± 0.04 |

With natural powers, on a half, 16 starts: `mixed-together` 0.39 ± 0.06 and 0.53 ± 0.03, `mixed-apart` 0.38 ± 0.03 and 0.52 ± 0.03, the table alone 0.24 (`swap.md`). There the map adds nothing that can be seen.

Start by start on the whole table (order, 24 starts): `both-signs` less `each-signs` +0.208 ± 0.032 (19 of 24), so what is odd in `Up` and in `Down`, to lowest order the map `Σ_i Down_i ⊗ Up_i`, holds a fifth;
`up-signs` less `each-signs` +0.005 ± 0.043, so what is even in `Up` and odd in `Down`, to lowest order the drive, holds nothing; `both-signs` less `mixed-together` +0.163 ± 0.040 (20 of 24): products of four and more count;
`together-and-mean` less `mixed-together` +0.048 ± 0.031, not told from 0.

**Is the choice a sum of the classes of parity?** For a sum, both + up + down − 2 each would be `order`. By the order: 0.44 + 0.24 + 0.27 − 0.46 = 0.49 ± 0.07 against 0.93. By the overlaps, turned into the `ρ` of hidden normal scores: 0.58 + 0.38 + 0.41 − 0.57 = 0.80 (error about 0.1) against 0.98.
The two measures disagree about how much, 0.45 or 0.18, but both say that a part acts only when the classes are the drawn ones together. The first assumes that the logarithms are the score, the second that the scores are normal; neither is shown.

## The waves feel one another

Whole table, 12 starts, everything kept but one thing (overlap; order):

| drawn anew | share of the rows' power | overlap | order |
|---|---|---|---|
| the direction of the constant | 1% | 0.58 ± 0.06 | 0.73 ± 0.04 |
| the plane of one wave of the 47 | 2% | 0.73 ± 0.04 | 0.81 ± 0.02 |
| the row of the number 0 | none | 1.00 | 1.000 |
| nothing but the batch order (`order`) | | 0.88 | 0.93 |

The constant less `other-wave`: −0.080 ± 0.034 in the order (lower in 9 of 12), with half the power changed. So it counts for more than a wave, but one wave counts too, and there are 47.

*Units*, on a half (kept: units drawn at random or by owner, the others new): 13% of the units, the owners of the winners 0.07 ± 0.05 and 0.19 ± 0.05, drawn at random 0.17 ± 0.06 and 0.17 ± 0.07; 87%, not the owners 0.41 ± 0.05 and 0.61 ± 0.04 (11 starts),
drawn at random 0.55 ± 0.05 and 0.70 ± 0.04. Owners are not told from others (+0.02 ± 0.07; +0.08 ± 0.06).

*Transplants*, on a half; chance for a wave to win: 13%.

| moved between a winner and a loser | loser wins | winner stays | loser wins, 6 pairs at once | winner stays |
|---|---|---|---|---|
| plane and readings (`one-wave`, `moved-waves`) | 6 of 12 | 1 of 12 | 29 of 74 | 13 of 74 |
| readings only (`one-readings`, `moved-readings`) | 3 of 12 | 2 of 12 | 13 of 74 | 13 of 74 |
| plane only (`one-plane`) | 1 of 12 | 4 of 12 | | |

A win goes with the wave as a whole and leaves with either half of it. Twelve pairs are few: only the first row is clearly above chance.

## Predictions

| | foretold | seen | held |
|---|---|---|---|
| `order`, `half` in `equal` | 0.80, 0.45 | 0.81, 0.37 | yes; 1.5 errors low |
| `channels`: Adam's axes do not matter | 0.80 | 0.62 ± 0.06 | **no** |
| `table`, `phase-sums` | 0.08, 0.10 | −0.03, 0.04 | lower |
| `mixed-together` in `equal`, `natural` | 0.45 (later 0.25), 0.55 | 0.29, 0.39 | **no**; the later one yes |
| `mixed-apart` | 0.25, 0.40 | 0.08, 0.38 | **no**, yes |
| `up-signs`, `both-signs` in `equal` | 0.30 (later 0.5, and above), 0.50 | 0.18, 0.27 | **no**: the odd part keeps more, not the even one |
| `totals-and-copies`, `readings`, `amplitudes` | 0.35, 0.40, 0.25 | 0.20, 0.20, 0.10 | **no** |
| `amplitudes-and-sums`: each wave for itself | 0.55 | 0.10 | **no**, the largest miss |
| `own-units` against `random-units`; `other-units` | 0.25 to 0.15; 0.50 | 0.07 to 0.17; 0.41 | **no**; within 2 errors |
| `random-others` a little above `other-units` | 0.50 | 0.55 | yes |
| `labels` | 0.40 | 0.26 ± 0.06 | **no** |
| `moved-waves` | half win, 15% stay | 39%, 18% | partly |
| `moved-readings` | 40%, 25% | 18%, 18% | **no** |
| `seconds-own`, `moments-own` | 0.20, 0.35 | 0.10, 0.14 | **no** |
| `together-and-thirds`, control as `mixed-together` | 0.45 | 0.30; 0.23 against 0.29 | **no**; yes |
| whole table: `order`, `table`, `mixed-apart` | 0.85, 0.03, 0.12 | 0.88, 0.01, 0.16 | yes |
| whole table: `mixed-together`, `both-signs`, `up-signs`, `together-and-thirds` | 0.40, 0.45, 0.10, 0.60 | 0.25, 0.33, 0.19, 0.17 | **no** |
| `up-`, `down-`, `each-signs`, the sum | 0.28, 0.22, 0.16; 0.9 | 0.19, 0.20, 0.14; 0.80, by the order 0.49 | partly |
| `one-wave`, `one-readings`, `one-plane`: the loser wins | 40%, 30%, 12% | 50%, 25%, 8% of 12 | yes, few |
| `other-mean` | 0.45 | 0.58 ± 0.06 | 2 errors high |
| `together-and-mean` above `mixed-together` | +0.10 | +0.03 ± 0.05; order +0.05 ± 0.03 | not shown |
| `other-wave`, `other-zero` (order) | 0.85 each | 0.81, 1.000 | about; the row of 0 does nothing at all |

Not run: `table-and-up`, `table-and-down`, `units`, `rows-turned`, `totals`, `down-signs` on a half, `other-mean`, `other-zero` and `together-and-mean` on a half, and the `natural` arms but two. For (b) of the task, the inner products of the rows alone, `table` is a bound: it keeps those products
and all else about the rows, and keeps 0.

## Limits

- One recipe, 12 to 24 starts an arm. Differences below 0.1 in the overlap say nothing.
- The arms that mix or redraw units also give Adam other axes. That alone costs 0.19 ± 0.07 of the overlap and 0.09 ± 0.02 of the order (`channels`), so an arm that kept all that matters would reach 0.62 and 0.83 on a half, not 0.81 and 0.92.
- On a half an arm shares the half with the whole start, so what it keeps includes what that half makes of the kept part; on the whole table it does not. The two frames agree.
- A sign turned round keeps *all* products of its class, of any degree. "The map" and "the drive" name the lowest one. `mixed-together`, which keeps the map to the last digit, agrees: 0.28 against 0.14 for `mixed-apart` (+0.11 ± 0.07, 12 starts).
- The products of three were kept for one wave, for four fixed waves, and with the bias. All products of three have more entries than the weights; what lies in the others was not tested, nor what training makes of them.
- The controls `other-wave` and `other-zero` were added after three networks of `other-mean` had been read, and the second dozen of starts on the whole table after the first had been.

## Commands

    RUSTFLAGS="-C target-cpu=native" cargo build --offline --release     # without the flag the processor's trainer is some ten times slower
    BINARY causes sufficient train|host OUT.csv equal|natural|equal-all|natural-all ARM,ARM 1001..1012 [REFERENCE.csv]   # the reference holds the winners of the whole starts
    BINARY causes sufficient compare FILE.csv...
    BINARY causes sufficient differ equal-all both-signs each-signs FILE.csv...

Outputs in `runs/race/fit-sufficient`: on a half `equal-whole.csv`, `equal-c1.csv`, `card-1.csv` to `card-8.csv`, `equal-g4.csv`; on the whole table `all-1.csv` to `all-9.csv`; `natural` from `shared.csv`, `natural-1.csv`; card against processor `check-card.csv`.
The other files there are pieces of jobs that were stopped and are not used.
