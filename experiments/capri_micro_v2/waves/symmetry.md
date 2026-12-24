# The symmetry behind the waves

Track *symmetry* of S16 (`task.md`). Code: `src/race_symmetry.rs`, command `symmetry`. The first three
sections were written and committed before any of the runs below was made.

## Question

Which symmetries does training on `a / b mod 97` have, what do they force, why are the characters
`cos(2πk log x / 96 + φ)` the only patterns that can grow apart from each other, and what does the
symmetry say about *which* of the 48 frequencies a network keeps?

## Derivation

Write `n = 96`, `S` for the trained cells, `T(a, b, q) = 1` if `q = a / b` and 0 otherwise.

1. **Relabelling commutes with training.** For a permutation `σ` of `0..96` with `σ(0) = 0` let `σθ` be
   the network whose row of `x` is the old row of `σ(x)`, `Up` and `Down` unchanged. A number enters
   the network only through its row, so `z_q(a, b; σθ) = z_{σq}(σa, σb; θ)`. AdamW treats every entry of
   the table alike, so it commutes with a permutation of the rows. Hence training `σθ` on the cells
   `σ⁻¹S` gives `σ` of what training `θ` on `S` gives, at every update, provided the *answers* agree:
   `σ(a / b) = σ(a) / σ(b)`. On the 96 units that says `σ` is an automorphism of the cyclic group, so
   `σ(x) = x^m`, `gcd(m, 96) = 1`: exactly 32 maps. As `log x^m = m log x`, a wave of frequency `k`
   becomes one of frequency `mk`.
2. **So the task cannot choose.** The rows of the start are independent draws of one law and the half
   is a uniform one: `σθ` and `σ⁻¹S` are as likely as `θ` and `S`. Hence `P(K) = P(mK)` for every set
   `K` of final frequencies. The maps move `k` through all frequencies with the same `gcd(k, 96)`: the
   48 folded frequencies fall in 11 orbits of 16, 8, 8, 4, 4, 2, 2, 1, 1, 1 and 1. A set that the maps
   leave alone is a union of orbits. Any other set comes with up to 15 other sets (`m` and `−m` agree)
   that are exactly as good, and a rule that names one of them from the task alone does not exist.
3. **Three roles, more symmetry.** Read as three separate tables `u(a)`, `v(b)`, `w(q)`, the full table
   is also kept by `a → ga, q → gq` and by `b → hb, q → q/h`: with the power maps `96² · 32 = 294,912`
   triples of permutations. (Setting `b = 1`, then `a = b`, in `γ(a/b) = α(a)/β(b)` shows that there are
   no others.) The network ties the three tables, one row per number, so of these only the 32 power
   maps act on its weights: `x → gx` in all three roles would need `ga/(gb) = g(a/b)`.
4. **Schur.** Under the two shifts the product of a pattern `χ_i(a) χ_j(b) χ_l(q)` picks up a phase
   unless `j = −i`, `l = −i`. So a trilinear form kept by the shifts couples the wave `k` of `u` to the
   wave `k` of `v` and `w` and to nothing else: one number for each `k`. For the table itself the
   numbers are equal, `T = √n Σ_k χ_k ⊗ χ̄_k ⊗ χ̄_k` with `χ_k` of length 1.
5. **No other basis.** Equal weights would leave a *matrix* diagonal in every orthonormal basis; that is
   the case of `δ(q, a)`. A three-way table is different: a sum of `n` products with three invertible
   factor matrices has only one such decomposition, up to order and scale (Jennrich, Kruskal). So the
   characters are the only patterns that the table couples each to itself alone.
6. **The first phase is blind to waves.** `⟨r_a, r_a⟩ = W = 128` for every row, so an untrained network
   answers `q = a` with near certainty and the force on the logits is `δ(q, a/b) − δ(q, a)`. The second
   part is diagonal in every basis, and it adds up over the 96 divisors while the first does not. Waves can
   only be preferred once `q = a` is unlearned and the answers are near uniform, loss `log 97 = 4.57`.
   In the curves of `runs/race/seeds` that is near epoch 30.
7. **What breaks the diagonal form**, with the share of the power that stays on the diagonal:
   - part of the table: on the trained cells every phase `χ_k(a) χ̄_k(b) χ̄_k(q)` is 1, so the diagonal
     keeps `|S|² / n²` of the power `|S|`: a share of exactly `ρ = |S| / n²`, one half for the half
     table, 1/18 for a minibatch. The rest is spread over all `n³` couplings, `1/n` of the diagonal's
     strength each;
   - `W = 128` channels for 96 numbers: the update of `Up` reaches the table through `r rᵀ`, which is
     `W` times (1 + noise): `1 / (1 + 96/128) = 0.57` of the power stays;
   - Adam takes the sign of a first step: `2/π = 0.64` of the power of a Gaussian gradient stays in
     proportion to it, `8/π² = 0.81` of one wave's, the rest at `3k, 5k, …`. It keeps every permutation of
     numbers exactly, and loses the rotations of the channels;
   - `f` beyond second order, the scale `s(a, b)`, and the probabilities once they differ from `1/97`.

## Predictions

Kept share of two sets of main frequencies: `2 |A ∩ B| / (|A| + |B|)`. Main: 5% of the units' strength at
epoch 300 (`explain::main_frequencies`). Chance is computed from the sets of different seeds; for 9 of 48
it is about 0.19.

Sixteen networks (seeds 1001..1016) trained for 300 epochs, each from changed starts:

| arm | change | expected share kept, mean over seeds |
|---|---|---|
| `power` | rows `r_{x^m}`, cells mapped too, against `mK` | ≥ 0.95; against `K` itself ≤ 0.25 |
| `rounding` | the last bit of every weight flipped | within 0.05 of `power` |
| `power-start` | rows `r_{x^m}`, cells not mapped, against `mK` | 0.45 to 0.75 |
| `channels` | table, `Up`, `Down` turned by one random unitary of the 64 channel pairs: the same function, another frame for Adam | 0.5 to 0.8, more than `power-start` |
| `shift` | rows `r_{gx}`, cells mapped: every amplitude the same, the phase `φ_u − φ_v − φ_w` turned by `k log g` | 0.2 to 0.5, less than `power-start` |

If the start's *amplitudes* chose the winners `shift` would keep as much as `channels`.

A push: at a saved state the part of the table in one plane of a basis (48 characters, 48 additive waves,
48 random planes) is shrunk by a tenth; how the change made by one gradient, or by ten updates of
AdamW, differs from the unpushed one is split into the pushed plane and the rest. *Own share* is the
power in the pushed plane. Chance: 2/97. Eight seeds.

- Epoch 0: the three bases within 0.15 of each other, all of them between 0.4 and 0.7 (point 6).
- Epochs 30 to 100, one gradient: characters at least 0.6 on the full table and 0.3 to 0.5 on the half;
  additive and random at most 0.15 on both.
- Ten updates of AdamW: 0.25 to 0.5 for characters on the full table, less than one gradient's.
- The label tensor `T` alone (derived, checked in a test): diagonal share 1 on the full table and `ρ` on a
  part in characters; under 0.05 in the other two bases, whatever the matching of patterns.

## Second round, written after the count by orbit was read and before any run of `orbit`, `push` or `climb`

The count of the main frequencies at epoch 300 over the 120 networks of `runs/race/seeds` then present
(no number was foretold for it, only the law of point 2): no orbit of the power maps is uneven, but 48,
the one real character among the 48, is main in 53% of the networks and every other frequency in 7 to 19%.
The symmetry permits it, 48 being alone in its orbit. What the table says about it:

8. **Summits.** One unit with patterns `u, v, w` of length 1 and without constant part gains from the table
   `T(u, v, w) = Σ_{a,b} u(a) v(b) w(a/b) ≤ Σ_k c_k |u_k| |v_k| |w_k|`, `c_k = √(n/2) = 6.93` for
   `k < 48` and `c_48 = √n = 9.80`, a sign wave having all its power in one pattern instead of two. At
   a pure wave the loss of moving `ε` into another is of order `ε²` and the gain of order `ε³`, so each of the
   48 is a local maximum; a critical point on several frequencies has `|u_k| = |v_k| = |w_k| ∝ 1/c_k`,
   where moving power towards one of them gains, so it is a saddle. So the local maxima are the single
   waves with `φ_u − φ_v − φ_w = 0` and nothing else. For comparison: one memorized cell has `T = 1`,
   three random patterns `T ≈ ±0.10`.

`climb`: 2000 units from Gaussian `u, v, w`, normalized steps up the gradient of `T`, on the full table, on
the halves of seeds 1001.., and on tables `q = π(a / b)` spoiled by drawing every row's answers in a random
order (a table of no group). Expected:

- full table: at least 99% of the units end with 0.99 of the power of each role in one frequency, and at
  least 80% of them in the frequency where `c_k |u_k| |v_k| |w_k|` was largest at the start;
- half table: at least 90% end with 0.9 in one frequency;
- each `k < 48` takes 2% of the units within noise, 48 fewer than that: its larger `c` does not make up
  for its power at the start being half. So a unit alone does not explain why 48 is favoured;
- rows in random order: fewer than 5% of the units above 0.5 in one frequency.

## Third round, written after `push` on four seeds and `orbit` on five were read, before `pull`

`push` contradicts the predictions for epochs 30 to 100: of the answer of the loss's slope to a push of a
character only 0.13 stays in it, less than for additive waves (0.33) and random planes (0.25), on the half
and on the full table alike. Two faults of the measurement, found afterwards: each plane was pushed by its own
content, so the three bases were pushed along different directions of the channels, and the additive and
random planes hold a part of the row of 0; and the whole slope answers, of which the table is only a part.
The Schur argument speaks of a state that the shifts keep, and of the table's part. So:

`pull`: twelve planes of each basis, on the 96 units alone, pushed along the *same* random directions of the
channels by a tenth of the rows' RMS; the answer of the slope of the table's rows, for the loss as it is and
for the residual `1/97 − answer`, in which only the table pulls. Chance is 2/95 = 0.021. Expected, for the
table's pull at epochs 5, 30, 70: characters at least 0.6 on the full table and 0.3 to 0.5 on the half,
the other two at most 0.06 on both. For the loss: no expectation but that the bases differ less.

`orbit` goes on with seeds 1006 to 1012 for the arms `power-start`, `channels` and `shift` on the
processor (`orbit-plain`), 12 seeds and not 16, because the GPU is shared.

## Fourth round, written after a review of the results and before the runs of `batches` and `negative`

A review reran the track with its own code. Its objections, and what is run here to settle them; its numbers
were known when this was written, so only the lines marked *new* are forecasts.

- `batches`, seeds 1001 to 1012: the same start and half, another order of the minibatches. Without it
  neither another half nor turned channels has a control. The review's processor runs keep 0.845. Expected on the
  GPU: 0.80 to 0.90, more than `power-start` and `shift` by at least 0.1, more than `channels` by 0 to 0.15.
- `negative`, *new*, 24 networks (seeds 1019 to 1042, which the review did not use): the same start, cells and
  batches with the table `q = −a / b`. This turns the drive's phase by half a turn at every odd frequency and
  not at all at an even one. If the starting phase decided, the odd winners would be kept no more often than
  by chance (0.12 a frequency) and the even ones as in `batches`. Expected: kept 0.55 to 0.70 in all; even
  winners more often than odd ones by 0 to 0.15.
- `pull` by parts: the review finds that the noise of the half comes from the path past the block and not, as
  guessed here, from the odd part of the activation. Derived for it: with `A(a, q) = 1` on the trained cells, a
  matrix whose entries deviate from their mean by `±1/2`, a push `δr` of the rows is answered by four sums like
  `Σ_q A(a, q) δr_q / |S|` (two terms of the logit, two rows each), of power `(96/4) |δr|² / |S|²` each. With
  rows of RMS `1/√128` the answer per push is `128 √96 / 4656 = 0.269` in no direction of its own. The odd part
  `h/2` is the same bilinear form with `g Down Up / 2s` between the rows, a random matrix that keeps lengths, so
  it is `g / 2s ≈ 0.4` times that, 0.11, and a sixth of its power.
- `census`, `climb` and the order of the first weights are read again on data that the review has read.
- Added after the shutdown, when the 36 runs of `batches` and `negative` had been made and only their scores on
  the held-out half had been read. *New*, a graded measure beside the winners, the correlation of the units'
  strengths over the frequencies 1 to 47: `batches` 0.80 to 0.95; `negative` 0.55 to 0.75; in `negative` the even
  frequencies above the odd ones by 0 to 0.15; two seeds 0 ± 0.05. The review's reader, on the 12 runs of `shift`,
  had shown 18 of 22 winners kept where the phase was turned by less than 60° and 31 of 56 where it was turned
  further; if that is an effect of the phase and not of small numbers, `negative` must show it, evens above odds.
- `pull` by parts and with the probabilities held, `climb` with the constant left in, `thresholds` and `order`: the
  review's numbers are known, so these are repetitions and no forecasts.

## Fifth round, written after `batches` and `negative` were read and before the runs of `negative` on other seeds

`negative` on seeds 1019 to 1042 keeps 41 of 64 even winners and 28 of 69 odd ones (48 left out; difference per
network 0.30, standard error 0.09). The review's 18 networks, seeds 1001 to 1018, have 27 of 43 and 36 of 59
(0.07, standard error 0.10), from which it concluded that the phases do not decide. The two disagree, and the
question is the one that the arm was made for. So: `negative` on 40 seeds that nobody has used for it, 1043 to 1082,
and again on the review's 18 for the graded measures. The forecasts are for the 40.

- Winners kept: even less odd 0.10 to 0.25. Correlation of the strengths: even less odd 0.05 to 0.25.
- The dose. If the phase acts through the drive `Σ A B C cos(φ_u − φ_v − φ_w)` of the first weights, a frequency
  whose drive is turned over must lose strength where that drive was positive and gain it where it was negative.
  Correlation, over the 24 odd frequencies of a network, of the start's drive with the strength lost: +0.05 to
  +0.25. Over the 23 even ones, whose drive is not turned: 0 ± 0.06.
- If even less odd is under 0.05 in the 40, the first cohort was an accident and the review is right.

## Sixth round, written after the 40 networks of the fifth had been read, and before the readings below

The fifth round came out for the phase (results, section 5). Two things are missing, and neither needs a new run.

9. **What the symmetry says about the phase.** Rename the numbers of a run by `x → −x`: the start `θ`, trained on
   the cells `S` with the table `a / b`, becomes `σθ` trained on `−S` with the table `−a / b`, with the same strength at
   every frequency. `σθ` and `−S` have the laws of `θ` and `S`, and by the formula of `a / b` the drive of `σθ` is that of
   `θ` turned over at the odd frequencies. So the final strength under `−a / b` depends on the start's drive at an odd
   frequency exactly as under `a / b`, with the sign reversed, on the average over starts and halves. In other
   words: whatever link the odd drives of the start have with the final strengths over many networks *is* the effect
   of turning them over, not a mark of something else. With `r` that correlation and `ρ` the correlation of the strengths of
   `negative` with those of the original, the dose of the fifth round must be `2 r / √(2 (1 − ρ))`.

- `order`, a graded measure over the 200 networks: the dose (0.18 to 0.22 at `ρ = 0.45`) asks for `r` = 0.08 to 0.13,
  at odd and at even frequencies alike. (The review's order of 0.564 by the drive was known.)
- `negative`, all 82 networks, odd frequencies: `r` with the original's strengths, and `−r` within 0.05 with its own;
  even ones: `r` with both.
- Control: that even frequencies agree better than odd ones must be absent where no phase is turned. `power-start`,
  `channels`, `batches`, 12 networks each: 0 ± 0.1; the drive with the strength lost there: 0 ± 0.06.
- `compare` on seeds 1001 to 1018 is made again: the pairs of different seeds for its chance level had some
  originals twice (its largest value was 1.000).

## Seventh round, written after the readings of the sixth, and before the runs of `half`

The control of the sixth round is open in one place: under another half (`power-start`, 12 networks) the strengths agree
better over the even frequencies than over the odd ones by 0.14, standard error 0.09, though no phase of the start is
turned. If that is real, the 0.22 of `negative` is not the phase's alone. So: `half`, 40 networks, seeds 1043 to 1082, the
start of `negative` and of the originals on the half of the seed 7000 higher, the table `a / b` as it is. This is the
last training of this track.

- Even less odd in `half`: 0 ± 0.08. At 0.12 or more the difference in `negative` is no measure of the phase, and only
  the reversal of the drive's sign (sixth round) speaks for it.
- The drive with the strength lost: 0 ± 0.06, over the odd and over the even frequencies.
- Correlation of the strengths 0.55 to 0.70. On the same 40 seeds the even frequencies of `negative` (0.65) agree as
  well as those of `half`, within 0.1, and the odd ones (0.43) worse than those of `half` by at least 0.1.


## Results of the twins

Commands at the end; the tables are printed by `count-arms`. Median (10% to 90%) over networks. The plain twins repeat the shared checkpoints: seed 1099 at epochs 45, 70 and 150 has
the same `N`, `Σ S` and waves as in its own run.

**A, a head start.** Tilt 1.1 against 1/1.1, 24 networks at each epoch.

| tilted at, read at | lead in `ln S` | grew in | growth of the plain twin, mean `ln` | exponent as fixed before | winners from the raised half |
|---|---|---|---|---|---|
| 45, at once | 0.49 (0.48 to 0.50) | | | | 0.87 |
| 45, 70 | 0.60 (0.58 to 0.61) | 24 of 24 | 0.55 | 0.37 (0.33 to 0.39) | 0.85 |
| 45, 100 | 0.82 (0.78 to 0.85) | 24 of 24 | 1.05 | 0.50 (0.46 to 0.52) | 0.82 |
| 45, 150 | 1.33 (1.19 to 1.48) | 24 of 24 | 1.37 | 0.74 (0.66 to 0.79) | 0.83 |
| 70, at once | 0.49 (0.49 to 0.50) | | | | 0.79 |
| 70, 100 | 0.57 (0.56 to 0.59) | 24 of 24 | 0.50 | **0.30 (0.25 to 0.34)**, foretold 0.4 to 1.0 | 0.69 |
| 70, 150 | 0.94 (0.83 to 1.04) | 24 of 24 | 0.82 | 0.78 (0.65 to 0.86) | 0.74 |

With the halves of another seed the lead is 0.00 to −0.06. The lead at once is 0.49 and not 0.57. The forecast for 70 to 100 fails: the lead grows, but slower than the
2/3 law. Where it is lost (chosen after seeing this): a table's share of a wave has the lead `4 ln 1.1`, and three tables stand in `S`, which makes 0.57; 25 epochs later
the tables hold 0.46 (tilt at 45) or, 30 epochs later, 0.44 (tilt at 70), while the units have gone from −0.08 to 0.14. A change put into the table alone partly wears off there and is
taken over by the units; the law for a lead shared by all six factors does not describe that passage. Read wave by wave from one epoch to the next (the lead of
each wave grown by its own plain growth, `settled_table`), the exponent is 0.36 and then 0.54, 0.62 for the tilt at 45, and 0.29 and then 0.66 for the tilt at 70.
@AGAINTABLE@

Across the 48 waves of one plain network, with no intervention, the same law gives 0.40, 0.60 and 0.55 for the three intervals (10% to 90%: 0.30 to 0.50, 0.40 to 0.75, 0.35 to 0.65).

**B, another loss from epoch 150 on.** 16 networks.

| loss | N at 150 | 200 | 300 | 500 | Σ S at 500 | N above the plain twin's at 500 |
|---|---|---|---|---|---|---|
| T = 1, plain | 5.5 | 5.9 | 6.8 (5.3 to 7.5) | 7.5 (7.0 to 8.2) | 34 | |
| T = 0 | 5.5 | 2.3 | 2.6 (1.3 to 3.4) | 3.3 (2.1 to 4.4) | 87 | 0 of 16 |
| T = 0.3 | 5.5 | 7.2 | 10.1 (9.1 to 10.9) | 12.1 (11.5 to 12.9) | 47 | 16 of 16 |
| T = 3 | 5.5 | 5.5 | 5.3 (4.3 to 5.7) | 5.4 (4.6 to 6.1) | 19 | 1 of 16 |

All three forecasts of the number hold (3 or fewer; 8 or more; fewer than the plain twin). The forecast of which losers come fails: with the plain loss the rank correlation of
the amplitude at 500 with the amplitude at 150 is 0.83 (foretold 0.4), with the push at 150 −0.14 (foretold 0.4), with `amplitude^(2/3) · push` 0.80 (foretold 0.6, but no better than the amplitude alone).
Newcomers above 5% at epoch 500: 3 (1 to 4), 7 (6 to 8) with T = 0.3. @RANK@

**C, dear wrong answers.** 24 networks, 6 added in the loss to the logits `±D` steps off, `D` drawn twice for each network.

| | epoch 200 | epoch 300 | foretold at 300 |
|---|---|---|---|
| rank correlation, over the losers, of the difference of the amplitudes with that of `1 − cos(2πkD/96)` | 0.67 (0.36 to 0.80) | 0.50 (0.19 to 0.62) | 0.3 |
| above 0 | 24 of 24 | 24 of 24 | 20 of 24 |
| with the `D` of other networks | −0.01 (−0.20 to 0.17) | 0.00 (−0.19 to 0.18) | 0 |
| mean `1 − cos` of the newcomers at their own `D`, at the twin's | 1.44, 0.98 (43 newcomers) | 1.26, 1.11 (75) | 1.3 or more, 1.0 |

So the push of the loss acts on the losers as the arithmetic says when it is large and one-sided. In an undisturbed network it is there but does not order the losers, whose amplitudes differ by far more.
The number of waves did not change (6.4 and 6.1 at epoch 300).

**D, the spread of the head starts, set at epoch 45.** 16 networks.

@DTABLE@

**E, another epsilon from epoch 150 on.** 12 networks, against the plain twins of B.

| epsilon | N at 300 | N at 500 | above the plain twin's at 500 | Σ S at 500 |
|---|---|---|---|---|
| 1e-8, plain | 6.7 | 7.5 | | 35 |
| 1e-12 | 6.7 | **7.4**, foretold 9 | 2 of 12, foretold 10 | 33, foretold above 35 |
| 1e-6 | 6.7, foretold 6.0 | 7.0, foretold 6.3 | 1 of 12 | 32 |

Refuted: a smaller `epsilon` does not feed the late stage. A larger one slows it by half a wave.

A pattern seen afterwards and tested by nothing: over the plain, softer, sharper and `epsilon` twins the number goes with the total amplitude `Σ S`, whatever the arm (5.3 to 5.5 waves at 12 to 19; 5.9 at 20;
6.8 at 29; 7.0 to 7.5 at 32 to 35; 7.8 to 8.0 at 37; 7.2 at 38; 10 at 45; 12 at 47). The linear loss breaks it (2 to 3 at 87).
## Predictions

Rounds one to three were committed before their runs, except the counts by orbit, of which nothing was foretold.

| prediction | held |
|---|---|
| `power` keeps ≥ 0.95 against `mK` | yes, 0.99 |
| `power` keeps ≤ 0.25 against `K` | no, 0.30: the maps leave 0.23 of `K` in place |
| `rounding` within 0.05 of `power` | yes |
| `power-start` 0.45 to 0.75 | yes, 0.63 |
| `channels` 0.5 to 0.8, more than `power-start` | yes, 0.76; by 0.13, standard error 0.05 |
| `shift` 0.2 to 0.5, less than `power-start` | no, 0.66 |
| push at epoch 0: all bases 0.4 to 0.7, within 0.15 | yes |
| push at epochs 30 to 100: characters ≥ 0.6, others ≤ 0.15 | no: 0.14 and 0.26 to 0.34 |
| ten updates of AdamW: characters 0.25 to 0.5 on the full table | only at epoch 5; 0.11 at 0, 0.17 at 30 |
| label tensor: 1, `ρ`, < 0.05 | yes, tests: 1.000, 0.501, 0.012 |
| `climb`, full: ≥ 99% pure | yes, all |
| `climb`, full: largest pull at the start wins ≥ 80% | no, 41% |
| `climb`, half: ≥ 90% at 0.9 | yes, all |
| `climb`: 48 less than another | no, 1.65 times more |
| `climb`, rows in random order: < 5% above 0.5 | yes, none; nearly by definition |
| table's pull, full: characters ≥ 0.6, others ≤ 0.06 | partly: 0.42 to 0.57; others 0.02 to 0.04 at epochs 0 and 5, 0.07 to 0.09 at 30, 0.2 at 70 |
| table's pull, half: characters 0.3 to 0.5 | no, 0.07 to 0.26 |

Rounds four to seven, after the review. The commits: 86cceb999 at 14:46, the 24 runs of `negative` from 14:50; 11e962b7c
at 21:13 for the graded measures of those runs, of which only the scores on the held-out half had been read; 301990d76 at
21:20, the 40 runs from 21:21; d325c2461 at 21:54, the readings after it; e334b1953 at 21:59, the runs of `half` after it.
The numbers of `batches`, `thresholds`, `order` in pairs, `climb` with the constant and `pull` with the probabilities
held were known from the review: they are repetitions.

| prediction | held |
|---|---|
| `negative`, 24 networks: kept 0.55 to 0.70 | no, 0.535 |
| … even winners kept more than odd ones by 0 to 0.15 | no, 0.30, standard error 0.09: more |
| … strengths 0.55 to 0.75; even less odd 0 to 0.15 | yes, 0.58; no, 0.26, standard error 0.09: more |
| strengths of `batches` 0.80 to 0.95; two seeds 0 ± 0.05 | yes, 0.90; yes, 0.00 |
| derived: noise past the block 0.269, odd part 0.11 | yes, 0.268 and 0.113 |
| 40 networks: even winners less odd ones 0.10 to 0.25 | yes, 0.14, standard error 0.08 |
| … strengths, even less odd 0.05 to 0.25 | yes, 0.22, standard error 0.06 |
| … drive with the strength lost, odd +0.05 to +0.25 | yes, 0.183, standard error 0.038 |
| … the same, even 0 ± 0.06 | no, 0.107, standard error 0.038; in all 82 networks 0.044, standard error 0.026 |
| 200 networks: drive with the last strengths 0.08 to 0.13, odd and even alike | partly: 0.092; odd 0.065, even 0.111, standard errors 0.017 |
| 82 networks, odd: `r` turns to `−r` within 0.05 | yes, +0.074 to −0.122; even: +0.140 and +0.099 |
| no phase turned: even less odd 0 ± 0.1 | `channels` 0.03, `batches` 0.03; no in `power-start`, 0.14, standard error 0.09 |
| … drive with the strength lost 0 ± 0.06 | `power-start` 0.00, `batches` 0.02; no in `channels`, 0.10, standard error 0.055 |
| `half`, 40 networks (seventh round) | not run yet |

## Limits

- 300 epochs, one size, one rate; winners by the threshold of 5% of `explain`, not tuned here, with the correlation of
  the strengths beside it.
- 12 seeds where 16 were planned; `rounding` on 5, `power` on 8. Seven seeds of three arms ran on the
  processor against originals from the GPU, a difference of the size of `rounding`.
- The exact statement covers the renaming of numbers. Schur's needs a state that the shifts keep, which no
  random start is: it describes the table's part of the force, and `pull` measures how far it carries: 0.07 to 0.26 of
  the answer on the half. The step from there to the waves of a trained network is a conjecture.
- `shift` and `negative` also change which answer each trained cell has, hence the leaks that the half lets through.
  `negative` changes their sign where the wave of the answer is odd and nowhere else, so the odd frequencies lose the
  drive's sign and more of the leaks at once. The reversal of the correlation with the start's drive is the drive's; how much of
  the difference of 0.20 is, these runs do not say.
- A standard error is over networks. The 47 frequencies of one network compete and are not independent, which the errors
  over networks allow for and the counts of winners (52 of 133 and so on) do not.
- Why 48 is present so often is open. Its coupling is `√2` that of any other frequency per unit of power (point 8), which
  one unit alone turns into 1.65 times the wins; the networks give it twice the mean strength.
- Nothing here says why about six waves are left.
