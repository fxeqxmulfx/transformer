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
