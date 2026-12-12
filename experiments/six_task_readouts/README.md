# Which readout makes each of Xu's six tasks low-rank

Source: `review/flat_spectrum.md`, *The six tasks of a spectral-edge paper*, XS1 and XS3, and
Y. Xu, *Spectral Edge Dynamics Reveal Functional Modes of Learning* (2026),
`papers/arXiv-2604.06256v1/main.tex`, §2.1. Of the paper's six tasks modulo 97, `a + b`, `a − b`,
`a b` and `a² + b²` grok, and `a² + a b + b²` and `a³ + a b` do not. Lean proves two things
about them (`rank_one_and_flat_sixTasks`):

- each of the four tasks that grok has a character readout of rank 1;
- the other two are flat through every nontrivial additive character.

For `a³ + a b` the readout-free bound covers every readout. For `a² + a b + b²` nothing is proved
beyond the additive characters. So the question here is whether some other readout makes
`a² + a b + b²` low-rank.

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

`cargo run --release -- 97 89 101 103` writes `runs/p<p>/readouts.csv`, one row per kernel, and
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
