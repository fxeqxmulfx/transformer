# Which readout makes each of Xu's six tasks low-rank

Source: `review/flat_spectrum.md`, *The six tasks of a spectral-edge paper*, XS1 and XS3, and
Y. Xu, *Spectral Edge Dynamics Reveal Functional Modes of Learning* (2026),
`papers/arXiv-2604.06256v1/main.tex`, §2.1. Of the paper's six tasks modulo 97, `a + b`, `a − b`,
`a b` and `a² + b²` grok, and `a² + a b + b²` and `a³ + a b` do not. Lean proves two things
about them (`rank_one_and_flat_sixTasks`):

- each of the four tasks that grok has a character readout of rank 1;
- the other two are flat through every nontrivial additive character.

For `a³ + a b` the readout-free bound covers every readout. For `a² + a b + b²` the readout-free
bound proved later is weaker, `O(p^{7/8})` (`review/flat_spectrum.md`, XS5). So the question here
is whether some other readout makes `a² + a b + b²` low-rank. A second program asks how large
the constant of a readout-free bound can be for each task, and a third (the last section) whether
the four-variable estimate that would make that constant `O(√p)` for `a² + a b + b²` holds.

## What is measured

For a task `f` and a readout `φ : ℤ/p → ℂ`, the kernel is the `p × p` table `K = [φ(f(a, b))]`.
Its effective rank is `r_eff = (Σ σᵢ)² / Σ σᵢ²` (`review/flat_spectrum.md`, Setting). It equals
`p` when all `p` singular values are equal and 1 at rank 1. Every readout of three families is
measured:

- **ψ**: `ψ_r(x) = exp(2πi r x / p)` for `r = 1, …, p − 1`.
- **χ**: `χ^j(x) = exp(2πi j log_g x / (p − 1))` with `χ^j(0) = 0`, for `j = 1, …, p − 2` and the
  least primitive root `g`. A character is named by its order, `(p − 1) / gcd(j, p − 1)`, which
  does not depend on `g`.
- **one-hot**: `[x = c]` for `c = 0, …, p − 1`, Lean's `classKernel f c`.

The singular values come from a one-sided Jacobi SVD in double precision, after
`../code_dimensions/src/spectral.rs`. The rank counts the singular values above `10⁻⁹` of the
largest. For each task and family the table gives:

- the least `r_eff`, and the readout that attains it (the first one found, in case of ties);
- `‖K‖²_S2` at that readout, which for a one-hot kernel is its number of cells;
- the largest `r_eff`;
- the range of ranks.

The program also compares its numbers with six closed forms proved in Lean:

- `rank_taskKernel_separable`: rank 1 for `ψ_r(a ± b)` and `ψ_r(a² + b²)`.
- `isFlat_taskKernel_coupled`: every singular value of `ψ_r(a b)`, `ψ_r(a² + a b + b²)` and
  `ψ_r(a³ + a b)` is `√p`.
- `effectiveRank_taskKernel_add`: `r_eff = p − 1` for `χ(a + b)`.
- `rank_taskKernel_mul_mulChar`: rank 1 for `χ(a b)`.
- `rank_cubicKernelMulChar`: rank `(p − 1)/2` for `χ(a³ + a b)`.
- `effectiveRank_cubicKernelMulChar`: the closed-form `r_eff` of `χ(a³ + a b)`.

## Runs

| Run | `p` | `p mod 3` | `p mod 4` | Why |
| --- | ---: | ---: | ---: | --- |
| `p97` | 97 | 1 | 1 | the paper's prime |
| `p89` | 89 | 2 | 1 | `a² + a b + b²` vanishes only at `(0, 0)` |
| `p101` | 101 | 2 | 1 | as `p89`, above 97 |
| `p103` | 103 | 1 | 3 | `a² + b²` vanishes only at `(0, 0)` |

`cargo run --release -- 97 89 101 103` (the default program) writes `runs/p<p>/readouts.csv`, one row per kernel, and
`runs/p<p>/summary.md`. It takes 4.4 s on 12 threads. At every prime the six closed forms hold
to within `4·10⁻¹¹`.

## Result

At `p = 97`:

| Task | Readout | Least `r_eff` | Where | `‖K‖²_S2` there | Least / `p` | Largest `r_eff` | Ranks |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `a + b` | ψ | 1.00 | every `r` | 9409 | 0.010 | 1.00 | 1 |
| `a + b` | χ | 96.00 | every `χ` | 9312 | 0.990 | 96.00 | 96 |
| `a + b` | one-hot | 97.00 | every `c` | 97 | 1.000 | 97.00 | 97 |
| `a − b` | ψ | 1.00 | every `r` | 9409 | 0.010 | 1.00 | 1 |
| `a − b` | χ | 96.00 | every `χ` | 9312 | 0.990 | 96.00 | 96 |
| `a − b` | one-hot | 97.00 | every `c` | 97 | 1.000 | 97.00 | 97 |
| `a b` | ψ | 97.00 | every `r` | 9409 | 1.000 | 97.00 | 97 |
| `a b` | χ | 1.00 | every `χ` | 9216 | 0.010 | 1.00 | 1 |
| `a b` | one-hot | 1.99 | `c = 0` | 193 | 0.021 | 96.00 | 2–96 |
| `a² + b²` | ψ | 1.00 | every `r` | 9409 | 0.010 | 1.00 | 1 |
| `a² + b²` | χ | 36.58 | order 48 | 9216 | 0.377 | 41.80 | 46–49 |
| `a² + b²` | one-hot | 24.00 | `c = 5` | 96 | 0.247 | 48.75 | 24–49 |
| `a² + a b + b²` | ψ | 97.00 | every `r` | 9409 | 1.000 | 97.00 | 97 |
| `a² + a b + b²` | χ | 64.79 | order 32 | 9216 | 0.668 | 75.65 | 95–97 |
| `a² + a b + b²` | one-hot | 42.67 | `c = 5` | 96 | 0.440 | 86.22 | 48–97 |
| `a³ + a b` | ψ | 97.00 | every `r` | 9409 | 1.000 | 97.00 | 97 |
| `a³ + a b` | χ | 47.92 | every `χ` | 9216 | 0.494 | 47.92 | 48 |
| `a³ + a b` | one-hot | 31.01 | `c = 0` | 193 | 0.320 | 65.06 | 49–69 |

The least `r_eff` divided by `p` at all four primes, with the one-hot minimum taken over
`c ≠ 0`:

| Task | Readout | `p = 89` | `p = 97` | `p = 101` | `p = 103` |
| --- | --- | ---: | ---: | ---: | ---: |
| `a² + a b + b²` | χ | 0.656 | 0.668 | 0.672 | 0.671 |
| `a² + a b + b²` | one-hot, `c ≠ 0` | 0.449 | 0.440 | 0.449 | 0.440 |
| `a³ + a b` | χ | 0.493 | 0.494 | 0.494 | 0.494 |
| `a³ + a b` | one-hot | 0.323 | 0.320 | 0.318 | 0.318 |
| `a² + b²` | χ | 0.370 | 0.377 | 0.369 | 0.374 |
| `a² + b²` | one-hot, `c ≠ 0` | 0.247 | 0.247 | 0.248 | 0.252 |

What the runs found:

- **`a² + a b + b²` has no low-rank readout in any of the three families.** Its least `r_eff` is
  0.66–0.67`p` through a multiplicative character and 0.44–0.45`p` through a one-hot readout with
  `c ≠ 0`. That is above `a³ + a b`, at 0.49`p` and 0.32`p`, so among the six tasks it is the
  flattest through every family measured.
- **The one degenerate exception is a single cell.** For `p ≡ 2 mod 3`, `[a² + a b + b² = 0]`
  holds only at `(0, 0)` and has `r_eff = 1`. The `‖K‖²_S2` column shows it, and the same happens
  for `[a² + b² = 0]` at `p = 103`.
- **For `p ≡ 1 mod 3` the zero readout is the flattest one-hot readout.** There
  `a² + a b + b² = (a − ω b)(a − ω² b)` vanishes on two lines through `(0, 0)`, and `[f = 0]` has the
  largest one-hot `r_eff`: 86.22 at 97 and 91.56 at 103, within `10⁻³` of `8p/9`.
- **A task that groks needs only one low-rank family.** `a² + b²` has rank 1 through every `ψ_r`
  but `r_eff` of at least 0.37`p` through `χ` and 0.25`p` through one-hot readouts (`c ≠ 0`).
  `a + b` has `r_eff = p − 1` through every `χ`. `a b` is flat through `ψ`.

## What this does not show

- Three families are not every readout. The least `r_eff` of `a² + a b + b²` over all
  `φ : ℤ/p → ℂ` is not computed. No gradient search over `φ` is run, of the kind the torch check
  of `review/flat_spectrum.md` ran for `a³ + a b`.
- A high effective rank says nothing directly about learning. That torch check also found
  one-hot kernels that minimum-nuclear-norm completion never recovers, whatever their `r_eff`.
- Apart from the six closed forms, every number here is floating-point. The `8p/9` is a fit to
  two values, not a derivation.

## Every readout at once: the constant of a readout-free bound

The three families are a small part of all readouts. For every readout at once Lean has a bound
for `P(a) + a b` only, `sum_norm_sq_sum_poly_add_mul_le`: for `deg P ≥ 2`, every
`ρ : ℤ/p → ℂ` and every `h` with `Σ h = 0`,

    Σ_a |Σ_b ρ(P(a) + a b) h(b)|² ≤ C ‖ρ‖² ‖h‖²,   C = 1 + √((deg P − 1)(2p − 1)).

For a task `f`, let `C(f, p)` be the least `C` for which this holds with `f` in place of
`P(a) + a b`. Every flat task has `C ≤ p − 1`, and `a b` attains it (`review/flat_spectrum.md`,
XS5, by hand). For `a² + a b + b²` Lean proves `C ≤ √(8p + √7 p^{7/4})`, below `p − 1` from
`p = 83` on (`norm_sum_quad_readout_sq_le`); this was added after the runs below. The second
program, `every_readout`, asks how large `C(f, p)` is for each of the six tasks.

### What is measured

The program looks for `ρ, g, h` with a large `|Σ_{a,b} ρ(f(a, b)) g(a) h(b)|²` at
`‖ρ‖ = ‖g‖ = ‖h‖ = 1` and `Σ h = 0`; the largest value of this is `C(f, p)`. From each start `ρ` it
replaces in turn `g`, `h` and `ρ` by the best one given the other two:

- `g(a) = conj(Σ_b ρ(f(a, b)) h(b))`;
- `h(b) = conj(Σ_a ρ(f(a, b)) g(a))` minus its mean;
- `ρ(c) = conj(Σ_{f(a, b) = c} g(a) h(b))`.

Each is then normalized. The value never decreases, and the ascent stops when a step raises it by
less than `10⁻¹²` of itself. For the first 30 steps `ρ` stays fixed. The starts are every `ψ_r`,
every `χ^j`, every `[x = c]` and 64 random readouts. Each value found is a lower bound on
`C(f, p)`, not an upper one. For `a³ + a b` the program asserts that the value stays below the
Lean bound.

### Runs

`cargo run --release --bin every_readout -- 29 31 59 61 97 101 149 151 227 307` writes
`runs/every_readout/p<p>.md`: five primes of each class mod 3. It takes about four minutes on
12 threads. At `p = 61`, 1024 random starts in place of 64 reach the same values for
`a² + a b + b²` and `a³ + a b`, to the third decimal.

### Result

The largest value found:

| `p` | `p mod 3` | `a + b` | `a − b` | `a b` | `a² + b²` | `a² + a b + b²` | `a³ + a b` | Lean bound for `a³ + a b` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 29 | 2 | 29.000 | 29.000 | 28.000 | 29.025 | 8.022 | 6.278 | 11.68 |
| 31 | 1 | 31.000 | 31.000 | 30.000 | 31.001 | 8.532 | 8.538 | 12.05 |
| 59 | 2 | 59.000 | 59.000 | 58.000 | 59.000 | 10.294 | 8.235 | 16.30 |
| 61 | 1 | 61.000 | 61.000 | 60.000 | 61.007 | 10.279 | 10.159 | 16.56 |
| 97 | 1 | 97.000 | 97.000 | 96.000 | 97.003 | 12.334 | 11.016 | 20.65 |
| 101 | 2 | 101.000 | 101.000 | 100.000 | 101.003 | 11.115 | 9.490 | 21.05 |
| 149 | 2 | 149.000 | 149.000 | 148.000 | 149.002 | 12.106 | 9.407 | 25.37 |
| 151 | 1 | 151.000 | 151.000 | 150.000 | 151.000 | 12.550 | 13.263 | 25.54 |
| 227 | 2 | 227.000 | 227.000 | 226.000 | 227.000 | 12.805 | 11.036 | 31.10 |
| 307 | 1 | 307.000 | 307.000 | 306.000 | 307.000 | 15.272 | 14.188 | 36.01 |

What the runs found:

- **The four tasks that grok reach about `p`.** `a ± b` reach `p`, `a b` reaches `p − 1`, and
  `a² + b²` reaches `p` and at small primes slightly more, 29.025 at 29.
- **The two that do not stay far below `p`.** `a² + a b + b²` reaches 8.0 at 29 and 15.3 at 307,
  that is 0.28`p` and 0.05`p`. A least-squares line through the ten values on log–log axes has
  slope 0.24, against 0.25 for `a³ + a b`, whose bound proved in Lean grows with slope 1/2.
- **`a³ + a b` stays below its Lean bound at every prime,** 14.19 against 36.01 at 307.
- **The best start follows no pattern.** It is a `ψ_r`, a `χ^j`, a one-hot or a random readout
  depending on the prime and the task.

### What this does not show

- An ascent finds local maxima, so a larger value may exist at every prime.
- Ten primes up to 307 say nothing about the limit. The slope 0.24 is a fit, not a rate, and it does
  not show `C(a² + a b + b², p) = o(p)`.

## The four-variable estimate for `a² + a b + b²`

The Lean bound above comes from the energy of the row correlations
`M(a, a') = Σ_{f(a, b) = f(a', b')} h(b) conj h(b')`: `C ≤ (Σ |M|²)^{1/2} / ‖h‖²`, and Lean proves
`Σ |M|² ≤ (8p + √7 p^{7/4}) ‖h‖⁴` for centered `h`. A bound `Σ |M|² = O(p) ‖h‖⁴` would give
`C = O(√p)`. It is a sum over four variables,

    Σ |M|² = Σ_{b,d,b',d'} h(b) conj h(d) conj h(b') h(d') N(b, d, b', d'),

where `N` counts the `(a, a')` with `f(a, b) = f(a', b')` and `f(a, d) = f(a', d')`
(`review/flat_spectrum.md`, XS5). The third program, `four_cycles`, asks two questions. Does
`O(p) ‖h‖⁴` hold? And can it hold as a bound on a matrix, which would let a proof forget that the
four arguments are `h`, `conj h`, `conj h`, `h`?

### What is measured

- **The estimate itself.** An ascent over centered `h` maximizes `Σ |M|² / ‖h‖⁴`. Each step
  replaces `h` by the centered, normalized `∇ + 4 Σ |M|² · h`, where `∇` is the gradient in
  `conj h`. Every iterate is a centered unit vector, so the largest value reached is a lower bound
  on the best constant. The starts are `[x = 0]`, `ψ(c x²)` for `c = 1, 2, 3`, the indicator of
  `[0, p/2)` and 16 random vectors, with 150 steps each.
- **Matrix norms.** The four variables can be paired in three ways. Each pairing makes `N` a
  `p² × p²` matrix, and `h ⊗ conj h` (or `h ⊗ h`) lies in the arrays with zero row and column
  sums. Power iteration, 300 steps on the square of the projected matrix, gives a lower bound on
  its norm there for:
  - `(b, d) | (b', d')`: `N` itself, and its generic part `A`, which is Lean's
    `quadCycleGeneric` (`N − 1` where `(b − d)² ≠ (b' − d')²`, 0 elsewhere);
  - `(b, b') | (d, d')`;
  - `(b, d') | (d, b')`, only for `p ≤ 61` because a step costs `O(p⁴)`.

### Runs

`cargo run --release --bin four_cycles -- 29 31 59 61 97 101 149 151` writes
`runs/four_cycles/p<p>.md`. It takes 86 s on 12 threads.

### Result

Every entry is divided by `p`:

| `p` | `p mod 3` | `Σ \|M\|² / ‖h‖⁴` found | `N`, `(b, d) \| (b', d')` | its generic part `A` | `(b, b') \| (d, d')` | `(b, d') \| (d, b')` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 29 | 2 | 3.685 | 28.000 | 3.052 | 27.034 | 4.706 |
| 31 | 1 | 3.794 | 30.069 | 2.935 | 29.032 | 5.380 |
| 59 | 2 | 3.770 | 58.000 | 3.765 | 57.017 | 5.168 |
| 61 | 1 | 3.664 | 60.034 | 3.510 | 59.016 | 5.618 |
| 97 | 1 | 3.536 | 96.021 | 3.671 | 95.010 | |
| 101 | 2 | 3.455 | 100.000 | 3.880 | 99.010 | |
| 149 | 2 | 3.386 | 148.000 | 3.932 | 147.007 | |
| 151 | 1 | 3.366 | 150.013 | 3.770 | 149.007 | |

What the runs found:

- **The estimate holds numerically with constant about 4.** The largest `Σ |M|² / ‖h‖⁴` found
  stays between 3.4`p` and 3.8`p` and falls slowly from 31 to 151. If that is the truth,
  `C ≤ 2√p`.
- **It does not hold as a bound on `N` in either measured pairing.** In `(b, d) | (b', d')` the
  norm is `p (p − 1)`, exactly for `p ≡ 2 mod 3` and slightly more for `p ≡ 1 mod 3`. In
  `(b, b') | (d, d')` it is `(p − 1)²`. Both are of the trivial order `p²`. Both pairings contain a
  family where every pair of points shares about `p` cycles: `b = d` in the first and `b = b'` in
  the second. On such a family `h ⊗ conj h` has total weight `‖h‖²`, which costs about
  `p ‖h‖⁴` (in the first pairing Lean's `norm_sum_quadCycleResidual_le` bounds all pairs with
  `(b − d)² = (b' − d')²` by `8p ‖h‖⁴`), but a general array can concentrate on it.
- **The generic part does hold as a matrix bound, numerically.** With the pairs
  `(b − d)² = (b' − d')²` removed, the norm is 2.9–3.9`p`, and 3.5–3.9`p` from `p = 59` on with no
  upward trend. Together with Lean's `8p` for the removed pairs, a bound `‖A‖ ≤ K p` on the
  arrays with zero row and column sums would give `Σ |M|² ≤ (8 + K) p ‖h‖⁴` and `C = O(√p)`.
- **The pairing `(b, d') | (d, b')` is between the two** at 4.7–5.6`p` up to 61, too few primes to
  tell whether it grows.

### What this does not show

- Every number is a lower bound: an ascent and power iteration can stop below the maximum. The
  flat ratios are evidence for `O(p)`, not upper bounds, and eight primes up to 151 say nothing
  about the limit.
- Nothing here proves `‖A‖ = O(p)`. `A(x, y) = η(Δ(x, y))` is a `±1` matrix of size `p²`, and
  its norm is `O(p)` only with square-root cancellation over all four variables.

## The scaling blocks of the generic part

Lean proves `‖A‖ ≤ (9 √p + 7) p` for the generic part (`norm_sum_quadCycleGeneric_le_blocks`,
`review/flat_spectrum.md`, XS5). `A` is invariant under scaling, so the characters `χ` of
`𝔽_p^×` split it into blocks, `(p + 1) × (p + 1)` Hermitian matrices on the lines through `0`:

    M_χ(L, L') = Σ_ν χ(ν) A(x_L, ν x_L').

`‖A‖` is at most the largest `‖M_χ‖`, and `M_χ = 0` when `χ(−1) = −1`. Lean bounds every entry by
`4 √p + 2`, which gives only `O(p^{3/2})` for the norm of a block. The question here: is each
`‖M_χ‖` of order `p`, and if so, is it because the blocks have an exact structure (all
singular values alike, as for a multiple of a unitary) or because they behave like random
matrices?

### What is measured

- **`chi_blocks`** builds every block of `A` and reports, with `n = p + 1`, `H = M M*` and
  `σ² = tr H / n²` (the mean `|M(L, L')|²`):
  - `‖M‖` from 400 steps of power iteration on `H`, a lower bound;
  - the moments `m_k = tr (H / (n σ²))^k / n` for `k = 2, 3, 4`. A multiple of a unitary has
    `m_k = 1`; a random matrix with independent entries has the Marchenko–Pastur values 2, 5
    and 14 and `‖M‖ ≈ 2 σ √n`.
- **`cone_pairing`** tests an exact description of the blocks. In `u = b − d`, `s = b + d`,
  `Δ(x, y) = q(φ(y) − φ(x))` with `φ(u, s) = (u s, 3 s² + 4 u², u²)` and `q(z) = 9 z₁² + z₂ z₃`, and
  `Σ_{ξ₁² + 36 ξ₂ ξ₃ = 0} ψ(ξ · w) = p η(q(w)) + p² [w = 0]`. Lean proves this identity, rescaled
  to the cone `ξ₁² + 4 ξ₂ ξ₃ = 0` and `φ = (3 u s, 3 s² + 4 u², u²)` (`sum_cone_stdAddChar`).
  Splitting the cone `ξ₁² + 36 ξ₂ ξ₃ = 0` and the image of `φ` into their lines predicts, for
  `χ = θ²`, that the block `B_χ` of the full `[η(Δ)]` is unitarily equivalent to

      K_χ = T_θ* T_θ + T_θη* T_θη − 2p,   T_θ(L*, L) = θ(c(L*, L)),

  where `c(a, b; u, s) = 3 (a s + b u)² + 4 u² (a² − b²)` pairs the line `(a : b)` of the cone with
  the line `(u : s)`. If so, every block is at least `−2p`, and `‖B_χ‖ = O(p)` exactly when
  `‖T_θ‖ = O(√p)` for both square roots `θ` of `χ`. The lower bounds need no prediction: Lean
  proves that the form of `[η(Δ)]` is at least `−2p ‖Φ‖²` and every block of `A` at least `−4p`
  (`neg_two_mul_le_re_sum_quadCycleLegendre`, `neg_le_re_sum_scaleTwist_quadCycleGeneric`).
  The program compares `tr B_χ^k` with `tr K_χ^k` for `k = 1, …, 4`, gives the extreme
  eigenvalues of `B_χ` (power iteration), and measures `‖T_θ‖²` and the moments of `T_θ* T_θ`,
  normalized as above. A random `n × n` matrix with entries of modulus 1 has `‖T‖² ≈ 4n` and
  moments 2, 5 and 14.

### Runs

`cargo run --release --bin chi_blocks -- 31 37 61 101 151 199` writes `runs/chi_blocks/p<p>.md`
(3.6 s on 12 threads); `cargo run --release --bin cone_pairing -- 31 37 61 101 151 199` writes
`runs/cone_pairing/p<p>.md` (9.3 s).

### Result

Over the nontrivial even `χ` (the trivial `χ` is close to the mean); `‖M‖`, `σ²`, `λ` and `‖T‖²`
are divided by `p`:

| `p` | `‖M_χ‖`, range | mean `σ²` | mean `m₂, m₃, m₄` of `M_χ` | `λ_min(B_χ)` ≥ | `λ_max(B_χ)` ≤ | largest `‖T_θ‖²` | mean moments of `T_θ* T_θ` | largest `\|tr B^k / tr K^k − 1\|` |
| ---: | --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| 31 | 2.76–3.64 | 1.72 | 2.49, 9.8, 48 | −1.868 | 3.650 | 3.849 | 1.94, 4.72, 12.85 | 3·10⁻¹⁵ |
| 37 | 2.87–3.84 | 1.76 | 2.47, 9.4, 45 | −1.817 | 3.790 | 3.895 | 1.95, 4.74, 12.93 | 9·10⁻¹⁵ |
| 61 | 3.05–3.76 | 1.85 | 2.46, 9.3, 44 | −1.826 | 3.802 | 3.931 | 1.97, 4.84, 13.33 | 9·10⁻¹⁵ |
| 101 | 3.07–3.88 | 1.91 | 2.44, 9.1, 42 | −1.883 | 3.914 | 3.948 | 1.98, 4.89, 13.48 | 1·10⁻¹⁴ |
| 151 | 3.25–3.87 | 1.94 | 2.48, 9.5, 45 | −1.863 | 3.861 | 3.978 | 1.99, 4.94, 13.73 | 3·10⁻¹⁴ |
| 199 | 3.33–3.85 | 1.95 | 2.50, 9.7, 47 | −1.872 | 3.872 | 3.991 | 1.99, 4.95, 13.80 | 3·10⁻¹⁴ |

What the runs found:

- **Every block has norm 3–4`p`, with no upward trend up to 199.** The odd blocks vanish to
  `3·10⁻¹⁴`. The entries have mean square about `2p`, so the blocks are far from the trivial
  `(p + 1) · O(√p)`.
- **The blocks have no exact structure.** Their moments (about 2.5, 9.5, 46) are far from a
  multiple of a unitary (1, 1, 1) and stable in `p`.
- **The prediction `B_χ ≅ T_θ* T_θ + T_θη* T_θη − 2p` holds to rounding** at every prime, and
  the spectrum of each block lies between −1.9`p` and 3.9`p`. So the large side is the top, and
  it is set by `‖T_θ‖`.
- **`T_θ` behaves like a random matrix with entries of modulus 1.** The moments of `T_θ* T_θ`
  approach the Marchenko–Pastur values 2, 5 and 14, and `‖T_θ‖² / p` approaches the edge 4
  (3.85 at 31, 3.99 at 199). So `‖M_χ‖ = O(p)` holds here for the reason a random matrix has
  norm `O(√n)`, not through an algebraic identity.

### What this does not show

- The powers of `B_χ` and `K_χ` agree in four traces, not in the whole spectrum, and the
  reduction from the cone to `T_θ` is by hand here; the cone identity itself is in Lean.
- The norms and extreme eigenvalues come from power iteration, so they are lower bounds, and six
  primes up to 199 say nothing about the limit.
- `‖T_θ‖ = O(√p)` is the optimal operator norm for a matrix of values of a multiplicative
  character of a two-variable polynomial. `c` is irreducible over the algebraic closure, so it is
  not a quadratic function of a single group law `t ⋆ τ` on the lines, and `T_θ` is not visibly a
  convolution (by hand). Weil's estimate on the entries of `T_θ* T_θ`, one-variable character
  sums, gives only `‖T_θ‖ = O(p^{3/4})`, the `O(p^{3/2})` that Lean has for the blocks.
