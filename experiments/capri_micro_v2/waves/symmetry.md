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

# Results

Corrected after the review of 2026-12-24; what was withdrawn is listed below. Data in `runs/race/symmetry`. With `B` the
release binary, `T = 0.001:0.01:1e-8`, `C` the checkpoints of `runs/race/seeds`, `D = runs/race/symmetry/orbit`, and
`--bound 6` everywhere:

```
B symmetry orbit 128 1 128 D 1001 5 T original power power-start rounding channels shift     # GPU, 4 to 7 s a run
B symmetry orbit-plain 128 1 128 D 1006 7 T power-start channels shift   # processor, 34 s a run
B symmetry orbit-plain 128 1 128 D 1006 3 T power
B symmetry orbit 128 1 128 D 1001 12 T batches ; B symmetry orbit 128 1 128 D 1001 82 T negative
B symmetry orbit 128 1 128 D 1043 40 T half
B symmetry compare 128 1 128 D 1001 82 compare-1001-82.csv    # and 1001 18, 1019 24, 1043 40: the cohorts
B waves 128 1 128 seeds-300.csv C/*/e00300.bin ; B symmetry census 128 1 128 seeds-300.csv
B symmetry thresholds 128 1 128 C/*/e00300.bin ; B symmetry order 128 1 128 0,5,20,45 C/*/e00300.bin
B symmetry climb 128 1 128 2000 1001 4
B symmetry pull 128 1 128 pull-parts.csv 12 C/{1001..1004}/e{0,30,70}
B symmetry push 128 1 128 push.csv T C/{1001..1008}/e{0,5,30,70,150} ; B symmetry shares 128 1 128 push.csv
cargo test --release race_symmetry
```

The originals of seeds 1006 to 1082 are those of `runs/race/seeds`; those of seeds 1001, 1006, 1018, 1030, 1043, 1060 and
1082 were compared with the files there and are the same bit for bit. The processor's arms are built with
`RUSTFLAGS="-C target-cpu=native"`. The 12 runs of `batches` and the 18 of `negative` on seeds 1001 to 1018 repeat the
review's runs (same seeds, same order of the batches); they are not further evidence.

## 1. The symmetry is exact, and it moves the winners

Epoch 300, mean (least to largest) over the seeds. *Kept*: the winners that two runs share. *Strengths*: the correlation
of the two runs' strengths over the frequencies 1 to 47, without a threshold. Chance, from pairs of different seeds: kept
0.15 (0 to 0.42), strengths 0.00 (−0.21 to 0.74).

| arm | what differs from the original | seeds | kept | strengths |
|---|---|---|---|---|
| `power`, against `mK` | the names of the numbers | 8 | 0.99 (0.92 to 1.00) | 0.998 (0.991 to 1.000) |
| `rounding` | the last bit of every weight | 5 | 0.97 (0.92 to 1.00) | 0.999 (0.999 to 1.000) |
| `batches` | the order of the minibatches | 12 | 0.85 (0.62 to 1.00) | 0.90 (0.73 to 1.00) |
| `channels` | the frame of AdamW | 12 | 0.76 (0.50 to 0.91) | 0.79 (0.47 to 0.95) |
| `shift` | the phases, and which answer each cell has | 12 | 0.66 (0.43 to 0.83) | 0.68 (0.26 to 0.89) |
| `power-start`, against `mK` | the half, and the cells of each batch | 12 | 0.63 (0.43 to 0.86) | 0.66 (0.43 to 0.85) |
| `half` | the half, and the cells of each batch | 40 | 0.62 (0.36 to 0.89) | 0.69 (0.28 to 0.97) |
| `negative` | the phases of the odd frequencies, and which answer each cell has | 82 | 0.55 (0 to 0.93) | 0.57 (−0.08 to 0.93) |

- Renaming the numbers by `x → x^m` moves the main frequencies from `K` to `mK`, as reliably as a flip of the last bits
  leaves them. The two runs are one trajectory to a part in a million for 100 epochs (distance of the weights over the
  distance travelled, median, 1e-6 at epoch 100, 3e-5 at 200, 0.10 at 300; `rounding` 1e-6, 1e-5, 0.10). The review repeated it
  with a program of its own, `m = 29` and seeds 1101 to 1108: 0.98 (0.92 to 1.00).
- Against `K` itself `power` keeps 0.30 (0.15 to 0.50), above chance, because each map leaves some frequencies in place:
  0.23 of `K` on average, 48 under every map and others under some (`m = 17` fixes the multiples of 6). Without 48 it is
  0.23, against 0.12 by chance.
- The control for any change that also changes the batches is `batches`, not `rounding`. Differences on the same 12
  seeds: `batches` less `power-start` 0.22, standard error 0.03; less `shift` 0.19, 0.05; less `channels` 0.08, 0.04. So
  another half costs winners beyond its batches; that AdamW's frame does is not shown.

## 2. The law of the winners is kept by the power maps

200 networks at epoch 300, 6.1 (4 to 11) main frequencies each. Carrying each network's set by a random power map
leaves the law unchanged if point 2 holds, which gives the control.

- Unevenness within the orbits 27.4, control 36.8 (22.2 to 56.0 in 95% of 10,000 draws): no sign of a frequency favoured
  within an orbit, nor at any other threshold from 1% to 12% (share of the draws at least as uneven: 0.38 to 0.95).
- 198 of the 200 sets are kept by no power map but `±1`: the task has the symmetry, its solutions do not.
- Between orbits the symmetry says nothing. Ten of the eleven are alike, main in 0.09 to 0.13 of the networks a
  frequency. The eleventh is 48, and what it does depends on the threshold:

| a winner holds at least | 0.01 | 0.02 | 0.03 | 0.05 | 0.07 | 0.08 | 0.10 | 0.12 |
|---|---|---|---|---|---|---|---|---|
| share of the networks with 48 | 0.585 | 0.580 | 0.575 | 0.520 | 0.300 | 0.135 | 0.015 | 0 |
| with another frequency, mean | 0.230 | 0.179 | 0.152 | 0.120 | 0.104 | 0.099 | 0.088 | 0.077 |
| ratio | 2.5 | 3.2 | 3.8 | 4.3 | 2.9 | 1.4 | 0.17 | 0 |

  So 48 is often there and always weak. Its mean strength is 0.041 against 0.020, twice another's. Where it is main (104
  networks) it holds 0.073 (0.050 to 0.114), another main frequency 0.142; it is never among the three strongest, and it
  is the weakest of all in 49.

## 3. The table's summits are the single waves

2001 units from Gaussian patterns, `climb`, the constant part taken out of the patterns after every step:

| table | least power of a role in the winning frequency ≥ 0.99 | ≥ 0.9 | ends that another unit shares | coupling at the end | at 48 | at each other |
|---|---|---|---|---|---|---|
| full | 1.000 | 1.000 | 0.92 | 7.03 (6.93 to 9.80) | 0.034 | 0.021 (0.015 to 0.028) |
| half, 4 seeds | 0 to 0.035 | 1.000 | 0.90 to 0.92 | 3.64 to 3.67 | 0.031 to 0.040 | 0.020 to 0.021 |
| rows in random order, 3 tables | 0 | 0 | 0 to 0.003 | 2.58 (2.43 to 2.74) | | |

- The table's own coupling has no other summit without constant part. With the constant left in, 3.2% of the units on
  the full table and 3.1 to 4.0% on the halves end in the constant pattern, which is no wave, and all others in one wave.
- That units on a table without a group end in no wave is close to true by definition: such a table has no waves. What
  the control does show is that units there have no common ends (0 to 0.003 of the first 600 meet another, against
  0.92) and gain a third as much.
- Two predictions fail: the frequency with the largest pull at the start wins in 0.41 of the units, not 0.8; and 48 takes
  1.65 times the share of another frequency, not less. Between networks its mean strength is 2.0 times another's, so
  most of the gap that stood here (1.65 against 4.3) was the threshold's.
- **This is a unit alone on the table's coupling, not the network.** That networks end in waves *for this reason* is a
  conjecture. It is supported by the end state and by the tables without symmetry (`groups.md`), and section 4 shows
  how small a part of the force the coupling is.

## 4. The table's part of the force is diagonal in characters

Own share of the answer to the same push, `pull`, four seeds, mean (the range is within ±0.03; chance 0.021):

| pull of | cells | epoch | characters | additive | random | size of the answer |
|---|---|---|---|---|---|---|
| table | full | 0 | 0.54 | 0.02 | 0.03 | 0.10 |
| table | full | 30 | 0.42 | 0.07 | 0.09 | 0.10 |
| table | full | 70 | 0.57 | 0.21 | 0.22 | 0.13 |
| table | half | 0 | 0.074 | 0.020 | 0.025 | 0.33 |
| table | half | 30 | 0.13 | 0.07 | 0.08 | 0.27 |
| table | half | 70 | 0.26 | 0.19 | 0.19 | 0.30 |

(The first version had epoch 5 as well: 0.42 and 0.10 for characters, 0.03 to 0.05 for the others.) Only the table tells
the bases apart, and as derived. On the half its answer is three times larger and its own part about the same: ten
times the power is noise, without a direction of its own. At epoch 0 a character's own plane still gets 3.8 times the
power of any other single plane.

**Where the noise of the half comes from.** With the scales of the units' write held, the answer is the sum of three.
Size outside the pushed plane, per unit of the push, characters:

| cells, epoch | past the block, `⟨r_a, r_q⟩ + ⟨J r_b, r_q⟩` | odd part `h/2` | even part | together |
|---|---|---|---|---|
| half, 0 | 0.265 | 0.111 | 0.131 | 0.315 |
| half, 30 | 0.252 | 0.103 | 0.110 | 0.241 |
| half, 70 | 0.247 | 0.126 | 0.132 | 0.250 |
| full, 0 | 0.004 | 0.013 | 0.058 | 0.060 |

At epoch 0 the path past the block makes 70% of the noise's power, the even part 17%, the odd part 12%. On the full table
that path leaves nothing: it is what the missing half does not cancel. Derived in the fourth round, when the review's
0.267 was known: 0.269 past the block (found 0.268, own plane included), `g / 2s = 0.42` of it, 0.113, for the odd part
(found 0.113). The even part is the one that couples waves: on the full table it alone keeps 0.65 to 0.79 of its answer in a
character's plane, 0.02 to 0.17 in the other bases'.

**The slope of the whole loss**, full table (on the half: 0.52 in all bases at epoch 0; at epoch 30 0.48, 0.49 and 0.43, at a
fifth of the push 0.59 in all, with the probabilities held 0.14, 0.12 and 0.13):

| answer of | epoch | characters | additive | random | size | along the push |
|---|---|---|---|---|---|---|
| the loss | 0 | 0.62 | 0.61 | 0.61 | 0.91 | 0.03 |
| the loss | 30 | 0.49 | 0.50 | 0.43 | 7.1 to 8.2 | +1.76 |
| the loss, a fifth of the push | 30 | 0.60 | 0.60 | 0.60 | 9.6 to 9.8 | +1.85 |
| the loss, the probabilities held | 30 | 0.25 | 0.23 | 0.24 | 0.46 | +0.18 |

- At epoch 30 over 99% of the answer's power is the change of the probabilities: held, the size falls from 7.2 to 0.46. It
  points against the push (positive: the slope undoes it) and is the same in every basis. It is the stiffness of the
  softmax against a displacement of the rows, not the growth of one pattern passing to another.
- The difference between the bases, 0.49 against 0.43, is an effect of the size of the push: at a fifth of it, 0.60 in all.
- "Half of the answer goes elsewhere" means 0.5 spread over 47 other planes, 1/45 of the pushed plane's power each.
- What stands: the slope of the loss is not diagonal in characters, and at the network's own probabilities it does not
  prefer them at epoch 30 (0.25 against 0.23 and 0.24, each 0.17 to 0.33 over the seeds). Whether frequencies grow
  independently of each other this measurement neither shows nor refutes.
- `push`, the first design, pushed its bases along different directions of the channels; its shares (0.14, 0.34, 0.26 at
  epoch 30) are not to be compared with each other.

## 5. Amplitudes order the winners; the phases have a smaller part, and it is real

From the first weights of the 200 networks to their last strengths, 48 left out (`order`):

| quantity at epoch 0 | pairs of a winner and a loser in order, chance 0.5 | correlation with the last strengths, chance 0 |
|---|---|---|
| power of the rows | 0.846 (0.60 to 1.00) | 0.458 ± 0.008 |
| amplitudes of the units, no phase | 0.824 (0.55 to 0.98) | 0.434 ± 0.009 |
| drive, amplitudes and phases | 0.564 (0.08 to 0.91) | 0.092 ± 0.012 |
| drive / size, the phases alone | 0.561 (0.11 to 0.89) | 0.083 ± 0.010 |

By epoch 45 the drive orders 0.952 and the rows' power 0.943. The order by the rows' power is a correlation; that it is a
cause is the intervention of the track *swap* (`swap.md`), not of this one.

The first version said that the phases of the start are not what decides, from `shift`; the review said the same, from 18
networks of `negative` in which odd and even winners survive alike (36 of 59, 27 of 43). Both conclude too much from too
few. `negative` turns the drive over at every odd frequency and nowhere else. Correlation of the strengths with the
original's, and the correlation of the start's drive with the final strength, ± standard error over the networks:

| networks | strengths, even | strengths, odd | even less odd | drive with the strength, odd: original → `negative` | even: original → `negative` |
|---|---|---|---|---|---|
| 1001 to 1018, the review's | 0.72 | 0.63 | 0.10 ± 0.07 | +0.07 → −0.07 | +0.08 → +0.11 |
| 1019 to 1042 | 0.70 | 0.45 | 0.26 ± 0.09 | +0.07 → −0.18 | +0.12 → +0.12 |
| 1043 to 1082, forecast before the runs | 0.65 | 0.43 | 0.22 ± 0.06 | +0.08 → −0.11 | +0.18 → +0.08 |
| all 82 | 0.68 | 0.48 | 0.20 ± 0.04 | +0.07 ± 0.03 → −0.12 ± 0.03 | +0.14 ± 0.03 → +0.10 ± 0.03 |

- **The sign of the start's drive has an effect.** Turned over, it goes against the final strength as much as it went with
  it: the strength lost at the odd frequencies correlates with it by 0.198 ± 0.024 (82 networks; 0.183 ± 0.038 in the 40).
  Where the drive is not turned: 0.044 ± 0.026 at the even frequencies, 0.001 ± 0.043 in `power-start`.
- By point 9 the 0.092 of the 200 networks *is* this effect, and not a mark of something else (at an even frequency for
  another factor than −1). `2 r / √(2 (1 − ρ))` with `r = 0.098`, the mean of 0.074 and 0.122, and `ρ = 0.48` gives 0.19,
  found 0.198; with the 0.065 ± 0.017 of the odd frequencies in the 200 networks it gives 0.13 ± 0.03, which is 1.7 standard
  errors short. The review's own order by the phase, 0.552 ± 0.010, is five standard errors above chance and says the
  same.
- In winners: of the odd ones that had a positive drive at the start 52 of 133 are kept when it is turned over, of those
  with a negative one 68 of 116; of the even ones, 76 of 134 and 51 of 79.
- It is a small effect: 0.09 against 0.46 for the rows' power.
- **The control.** That even frequencies agree better than odd ones could be a habit of the network that any change brings
  out. In `half`, 40 networks on the same seeds 1043 to 1082 with another half of the table and no phase turned, it is
  absent. ± standard error over the networks:

  | seeds 1043 to 1082 | strengths, even | strengths, odd | even less odd | drive with the strength lost, odd | even |
  |---|---|---|---|---|---|
  | `half` | 0.71 | 0.68 | 0.03 ± 0.06 | 0.03 ± 0.04 | 0.03 ± 0.04 |
  | `negative` | 0.65 | 0.43 | 0.22 ± 0.06 | 0.18 ± 0.04 | 0.11 ± 0.04 |
  | `half` less `negative`, by network | 0.06 ± 0.05 | 0.25 ± 0.05 | −0.19 ± 0.06 | | |

  The even frequencies suffer from the turned table about as much as from another half; the odd ones, whose phases are
  turned, more. Winners kept: even 63 of 106 in `half` and 59 of 106 in `negative`, odd 71 of 121 and 56 of 121.

# What was withdrawn, and why

| claim of the first version | now |
|---|---|
| The starting phases are not what decides | Too strong. They carry less than the amplitudes, but turning them over changes the winners (section 5). The review's agreement with the claim rested on 18 networks and does not hold in 64 others |
| 48 is favoured strongly, 4.3 times another frequency | The threshold's. 48 is present 2.5 to 4.3 times as often for thresholds of 1 to 5%, rarer than another above 10%, 2.0 times as strong on average, and never among the three strongest |
| `K` itself is kept above chance because 48 is its own image | Each map leaves about 0.23 of `K` in place, 48 being only one of these |
| Another half and AdamW's frame change 0.37 and 0.24 of the winners | Read against `rounding`. Another order of the batches alone changes 0.15. Beyond it another half changes 0.22 ± 0.03, the frame 0.08 ± 0.04, which is not shown to be more than nothing |
| A unit climbing the coupling always ends in one wave | Only with the constant taken out by hand; left in, 3 to 4% end in the constant |
| No unit ends in a wave on a table in random order | True, but nearly by definition; replaced by the share of units that meet another, 0 to 0.003 against 0.92 |
| The noise of the half comes mostly from the odd part of the activation (a guess) | Refuted. 70% of its power comes from the path past the block, 12% from the odd part |
| The gradient of the whole loss sends half of a push into other patterns, so frequencies do not grow independently | The inference is withdrawn. The answer is the softmax's restoring force on a displacement; it is no measure of growth passing between frequencies |

The review's objections were all checked with the code of this track, and all hold but one: that the phases do not decide.
Its share of units ending in the constant (2.2 to 3.3% of 600) and its shares with the probabilities held (0.17 to 0.19)
are within the noise of the numbers here (3.1 to 4.0%, 0.23 to 0.25).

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
| derived, the review's 0.267 and 0.107 known: noise past the block 0.269, odd part 0.11 | yes, 0.268 and 0.113 |
| 40 networks: even winners less odd ones 0.10 to 0.25 | yes, 0.14, standard error 0.08 |
| … strengths, even less odd 0.05 to 0.25 | yes, 0.22, standard error 0.06 |
| … drive with the strength lost, odd +0.05 to +0.25 | yes, 0.183, standard error 0.038 |
| … the same, even 0 ± 0.06 | no, 0.107, standard error 0.038; in all 82 networks 0.044, standard error 0.026 |
| 200 networks: drive with the last strengths 0.08 to 0.13, odd and even alike | partly: 0.092; odd 0.065, even 0.111, standard errors 0.017 |
| 82 networks, odd: `r` turns to `−r` within 0.05 | yes, +0.074 to −0.122; even: +0.140 and +0.099 |
| no phase turned: even less odd 0 ± 0.1 | `channels` 0.03, `batches` 0.03; no in `power-start`, 0.14, standard error 0.09 |
| … drive with the strength lost 0 ± 0.06 | `power-start` 0.00, `batches` 0.02; no in `channels`, 0.10, standard error 0.055 |
| `half`, 40 networks: even less odd 0 ± 0.08 | yes, 0.03, standard error 0.055 |
| … drive with the strength lost 0 ± 0.06 | yes, odd 0.028, even 0.025, standard errors 0.04 |
| … strengths 0.55 to 0.70 | yes, 0.69 |
| … even frequencies as in `negative` within 0.1, odd ones above it by at least 0.1 | yes, 0.06 and 0.25, standard errors 0.05 |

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
  drive's sign and more of the leaks at once. The reversal of the correlation with the start's drive is the drive's. Of
  the difference of 0.20 in the strengths a part may be the leaks', though `half`, which draws all of them anew, costs
  the odd frequencies less.
- A standard error is over networks. The 47 frequencies of one network compete and are not independent, which the errors
  over networks allow for and the counts of winners (52 of 133 and so on) do not.
- Why 48 is present so often is open. Its coupling is `√2` that of any other frequency per unit of power (point 8), which
  one unit alone turns into 1.65 times the wins; the networks give it twice the mean strength.
- Nothing here says why about six waves are left.
