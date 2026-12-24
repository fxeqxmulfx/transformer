# What in the start is enough to keep the winners?

Track *fit-sufficient* of S16. Code: `src/race_causes/sufficient.rs`, command `causes sufficient`.

## Question

The first weights decide about half of who wins. The powers of the 48 waves in the number table are one part of that. The rest was called "the fit" of the
table, `Up` and `Down`, and no track says what it is. Here the start is taken apart by arms: each keeps exactly one thing of the start, draws the rest anew from the
same Gaussian law, and trains on the same half with the same batches. What keeps the winners is enough.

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
