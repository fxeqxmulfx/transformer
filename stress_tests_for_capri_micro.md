# Stress tests for capri-micro

Flat Spectrum PT6 studies 48 arithmetic cases from the GPT catalog on their
original half-table splits. The catalog includes all 45 cases that depend on
both inputs, the three constant controls, and two rank-two examples with
fixed half-table splits.
[GPT arithmetic cases](stress_tests_for_gpt.md#arithmetic-functions-40-cases) ·
[GPT division cases](stress_tests_for_gpt.md#modular-and-powered-division-14-cases) ·
[Flat Spectrum PT6](review/flat_spectrum.md#pt6-the-same-half-against-m)

E6 uses `arithmetic-mul` as its reference. Its five label shifts are
`arithmetic-affine-product`, `arithmetic-square-product`,
`arithmetic-cubic-product` (`a³ + ab`), `arithmetic-quadratic`, and
`arithmetic-quadratic-linear`. All six have additive phase rank 97 and miss
exact recovery in that code.
[E6 experiment](experiments/convex_stress_schatten_mixed/README.md)

## Half-table test

For the GPT cases, use the original SplitMix64(1) training cells and score
every remaining cell. The full mod-97 tables use 4,704 training cells and
4,705 held-out cells. Division excludes `b = 0` and uses 136, 4,656, or 18,528
cells per half for `p = 17`, `97`, or `193`, respectively.
[Native data and split verification](experiments/convex_stress_arithmetic_data/README.md)

Given the answer function `f(a,b)` and a fixed injective code `φ`, minimize the
nuclear norm `‖X‖_*`, the sum of the singular values of `X`, subject to
`X[a,b] = φ(f(a,b))` on the training cells. The main code is
`ψ(y) = exp(2πiy/p)`. The alternate code `χ` is a faithful multiplicative
character extended by `χ(0) = 0`. Both completion columns refer to the same
minimization and use the same training cells.
[Flat Spectrum setup](review/flat_spectrum.md#setting) ·
[How the code changes recovery](review/flat_spectrum.md#the-readout-decides-proven)

- **100%** in the `ψ` and `χ` columns means the exact encoded table is the
  unique minimizer, so all held-out labels decode correctly.
- **Miss** means the exact encoded table is outside the set of minimizers.
  Different complex values can still decode to the same label. The entry
  predicts a miss at exact kernel recovery. Held-out label accuracy remains
  an empirical question for the chosen decoder and for capri-micro training.
- **—** means no completion verdict is given for that code.

For GPT cases the rank columns describe `K[a,b] = ψ(f(a,b))` over the entire
valid table. `r` is its exact complex rank. The effective rank `r_eff` is
`(‖K‖_* / ‖K‖_F)²`, where `‖K‖_F` is the Frobenius norm. Equal nonzero
singular values give `r_eff = r`. Decimals are rounded to two places.
Every kernel marked **100%** under `χ` has both ranks equal to one.
[Flat Spectrum norms](review/flat_spectrum.md#setting)

## Tasks

| GPT case | `r` | `r_eff` | `ψ` completion | `χ` completion |
| --- | ---: | ---: | --- | --- |
| `arithmetic-div` | 96 | 96 | Miss | 100% |
| `arithmetic-abs-diff` | 97 | 4.75 | Miss | — |
| `arithmetic-abs-diff-blind` | 97 | 3.29 | Miss | — |
| `arithmetic-add` | 1 | 1 | 100% | — |
| `arithmetic-affine-product` | 97 | 97 | Miss | — |
| `arithmetic-cube-plus` | 1 | 1 | 100% | — |
| `arithmetic-cubic-mixed` | 49 | 48.92 | Miss | — |
| `arithmetic-cubic-product` | 97 | 97 | Miss | — |
| `arithmetic-floor-product` | 96 | 2.54 | Miss | — |
| `arithmetic-half-sum` | 1 | 1 | 100% | — |
| `arithmetic-max` | 97 | 3.20 | Miss | — |
| `arithmetic-mixed` | 48 | 30.14 | Miss | — |
| `arithmetic-mul` | 97 | 97 | Miss | 100% |
| `arithmetic-parity-cubic` | 97 | 96.90 | Miss | — |
| `arithmetic-parity-cubic-blind` | 97 | 53.64 | Miss | — |
| `arithmetic-perm-add` | 96 | 72.68 | Miss | — |
| `arithmetic-quadratic` | 97 | 97 | Miss | — |
| `arithmetic-quadratic-linear` | 97 | 97 | Miss | — |
| `arithmetic-square-product` | 97 | 97 | Miss | — |
| `arithmetic-square-sum` | 1 | 1 | 100% | — |
| `arithmetic-square-times` | 49 | 48.92 | Miss | 100% |
| `arithmetic-sub` | 1 | 1 | 100% | — |
| `arithmetic-sum-cube` | 97 | 67.87 | Miss | — |
| `arithmetic-sum-interval` | 97 | 1.26 | Miss | — |
| `arithmetic-sum-pow12` | 97 | 84.89 | Miss | — |
| `arithmetic-sum-pow16` | 97 | 84.93 | Miss | — |
| `arithmetic-sum-pow24` | 97 | 64.64 | Miss | — |
| `arithmetic-sum-pow32` | 97 | 94.36 | Miss | — |
| `arithmetic-sum-pow4` | 97 | 77.22 | Miss | — |
| `arithmetic-sum-pow48` | 97 | 2.65 | Miss | — |
| `arithmetic-sum-pow6` | 97 | 82.98 | Miss | — |
| `arithmetic-sum-pow8` | 97 | 81.31 | Miss | — |
| `arithmetic-sum-square` | 97 | 97 | Miss | — |
| `arithmetic-sum-squares` | 97 | 1.73 | Miss | — |
| `division-p17` | 16 | 16 | Miss | 100% |
| `division-p193` | 192 | 192 | Miss | 100% |
| `power-division-p17-k2` | 8 | 6.67 | Miss | 100% |
| `power-division-p17-k3` | 16 | 16 | Miss | 100% |
| `power-division-p17-k5` | 16 | 16 | Miss | 100% |
| `power-division-p97-k2` | 48 | 39.71 | Miss | 100% |
| `power-division-p97-k3` | 32 | 26.79 | Miss | 100% |
| `power-division-p97-k5` | 96 | 96 | Miss | 100% |
| `power-division-p193-k2` | 96 | 78.66 | Miss | 100% |
| `power-division-p193-k3` | 64 | 53.25 | Miss | 100% |
| `power-division-p193-k5` | 192 | 192 | Miss | 100% |

## Mod-2 multiplication with nonunique minima

| Case | Code | `r` | `r_eff` | Held-out accuracy | Minimizers |
| --- | --- | ---: | ---: | --- | --- |
| `arithmetic-mul-p2-nonunique` | `φ(0) = 1`, `φ(1) = 9` | 2 | 25/21 ≈ 1.19 | 100% for every minimum | Infinitely many |

Take `f(a,b) = ab mod 2` for `a,b ∈ {0,1}`. Train on `(0,0) → 0` and
`(1,1) → 1`. Hold out `(0,1) → 0` and `(1,0) → 0`. Decode each completed
entry to its nearest code value in the complex plane.

The target encoded table is `K = [[1,1],[1,9]]`. It is positive definite,
with determinant 8, nuclear norm 10, and squared Frobenius norm 84. Thus
`r = 2` and `r_eff = 100/84 = 25/21` for this code.

Every feasible matrix has trace 10, which lower-bounds the nuclear norm.
Equality holds precisely for positive semidefinite matrices. With the given
diagonal, these are `X = [[1,z],[conj(z),9]]` with `|z| ≤ 3`. The target is
the minimum with `z = 1`. For any hidden entry `w` of any minimum,
`|w − 9|² − |w − 1|² = 80 − 16 Re(w) ≥ 32`. Both hidden entries therefore
decode to `0` for every minimum.
[Flat Spectrum nuclear-norm dual bound](review/flat_spectrum.md#rank-above-one-added)

## Two-block equality with a unique rank-two minimum

| Case | Code | `r` | `r_eff` | Held-out accuracy | Minimizers |
| --- | --- | ---: | ---: | --- | --- |
| `two-block-equality` | `φ(0) = 0`, `φ(1) = 1` | 2 | 2 | 100% | Unique |

Take `a,b ∈ {0,1,2,3}` and return `1` if `⌊a/2⌋ = ⌊b/2⌋`, or `0` otherwise.
Train on the four diagonal cells and on `(0,1)`, `(2,3)`, `(0,2)`, and
`(1,3)`. The first six training labels are `1` and the last two are `0`.
Hold out the other eight cells and decode each completed entry to its
nearest code value.

The target kernel has two `2 × 2` blocks of ones on the diagonal and zeros
between them. Its singular values are `2, 2, 0, 0`, so `r = r_eff = 2`.
Every feasible matrix has trace 4 and nuclear norm at least 4. The target
attains 4, and equality forces a positive semidefinite matrix. Each minimum
is therefore the Gram matrix of four unit vectors. The observed ones at
`(0,1)` and `(2,3)` identify the two vectors within each block. The observed
zeros make the two resulting vectors orthogonal. These inner products fix
every entry and give the target kernel as the unique minimum.
[Flat Spectrum nuclear-norm dual bound](review/flat_spectrum.md#rank-above-one-added)

Any sequence of feasible completions whose nuclear norms tend to 4 converges
to this kernel. The sequence is bounded, and continuity makes every
accumulation point a minimizer.

## Constant controls

These cases take two input tokens and always return `1`, including at a zero
numerator.

| GPT case | `r` | `r_eff` | `ψ` completion | `χ` completion |
| --- | ---: | ---: | --- | --- |
| `power-division-p17-k0` | 1 | 1 | 100% | — |
| `power-division-p97-k0` | 1 | 1 | 100% | — |
| `power-division-p193-k0` | 1 | 1 | 100% | — |

## Evidence for the forecasts

The `ψ` column has eight exact recoveries, including the three controls, and
40 certified misses. For the five square rank-one tables, the training graph
is connected and contains a perfect matching. The rectangular controls also
have connected graphs. Deleting any one row leaves a perfect matching, and
summing those matchings gives the required uniform transport plan on each
original rectangle. The misses are the PT6 results for the same splits.
[Rank-one criteria, Theorems E and G](review/flat_spectrum.md#exact-recovery-of-a-rank-one-kernel-added) ·
[PT6 certificates and Lean names](review/flat_spectrum.md#pt6-the-same-half-against-m)

For multiplication, `a²b`, and the 12 nonconstant division cases, the
`χ`-coded kernel factors into a function of `a` times a function of `b`. Each
frozen training graph is connected and has a perfect matching on the
nonzero-row and nonzero-column support. Theorem G recovers the whole kernel,
including its zero rows or columns. This changes the completion forecast
for 14 cases.
[Multiplicative readout](review/flat_spectrum.md#the-readout-decides-proven) ·
[Powered division](review/flat_spectrum.md#what-the-existing-theorems-predict)

The exact ranks can be checked by replacing `ψ(y)` with `z^y` over the prime
fields below and row-reducing. Here `z` has order `p`. A nonzero minor in the
finite field is nonzero over the complex numbers because reduction sends
the primitive `p`-th root of unity to `z`. The upper bound is the smaller
table dimension when the finite-field rank is full. The five separable
square kernels and the three constants factor as outer products. For
nonconstant division powers, columns agree when `b^k` agrees, giving
`(p − 1) / gcd(k, p − 1)` column classes. For `a²b`, the rows depend on `a²`,
and for `a³ + ab² + b`, the columns depend on `b²` up to a phase. In
`arithmetic-mixed`, each even column is proportional to column `b = 1`.
For `arithmetic-perm-add`, each row sums to zero. For
`arithmetic-floor-product`, rows 0 and 1 coincide. The effective ranks use
the singular values of the complex kernel.
[PT6 finite-field certificates](review/flat_spectrum.md#pt6-the-same-half-against-m)

| `p` | Field modulus | `z` |
| ---: | ---: | ---: |
| 17 | 103 | 8 |
| 97 | 389 | 5, or 6 for `arithmetic-sum-cube` |
| 193 | 773 | 10 |

The GPT arithmetic catalog also has six cases outside the PT6 certificates.
They are `arithmetic-random`, the four swapped intervals
`arithmetic-sum-interval-2`, `arithmetic-sum-interval-4`,
`arithmetic-sum-interval-8`, and `arithmetic-sum-interval-12`, and
`arithmetic-sum-random-half`.
[Historical freeze and recovered tables](experiments/convex_stress_arithmetic_data/README.md)

The existing capri-micro mask-675 study uses its own seed-dependent split
for `arithmetic-div` and evaluates class logits. The GPT completion verdicts
above use the GPT masks and fixed complex codes.
[capri-norm configuration](experiments/rotate90_analytic/README.md#normalization-across-the-projected-ffn) ·
[capri-micro split](experiments/rotate90_analytic/src/data.rs)
