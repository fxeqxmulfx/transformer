# Can AdamW's box-KKT condition return the flat kernel at p = 3?

Sources:

- `review/flat_spectrum.md`, *Theorem A* and *WD13*.
- Z. Xie and Z. Li, *Implicit Bias of AdamW: ℓ∞ Norm Constrained Optimization* (2024),
  `papers/arXiv-2404.04454`, Theorem 1.1, which is `adamW_isKKT` in
  `src/Transformer/AdamWImplicitBias/Section1_Introduction.lean`.

Theorem A says that the flat kernel K of `a³ + a b` is never the minimum-nuclear-norm
interpolant from a proper set Ω of seen cells. That is where gradient descent ends as its
weight decay vanishes (WD7). AdamW ends elsewhere (WD13). With ε = 0, a convergent full-batch
run (no bias correction) ends at a KKT point of `min L(θ)` subject to `‖θ‖_∞ ≤ 1/λ`. This
experiment asks, at p = 3 and for cross-entropy, whether such a point can have the product
U Vᴴ = c K with c > 0.

**Answer.**

- When every cell is seen, it can.
- When one cell is unseen and U Vᴴ = c K is asked at every cell, it cannot. This holds at any
  width and for each of the nine choices of the cell, and it is checked exactly. For eight of the
  nine cells, c K on Ω alone is already impossible.
- The exclusion is arithmetic and fragile. KKT points whose product is close to c K exist, and
  they come closer as the width grows: 0.15% in L1 at width 60, unseen cell included.

So the KKT condition at ε = 0 does not separate the flat kernel from its neighbours. It does not
support Theorem A for AdamW.

**With ε > 0** (section *AdamW with ε > 0*), the picture changes. The limit identity of WD13
leaves no free coordinates: each column is one of finitely many critical points at the gain
`μ = κ(c)/(λε)`.

- Exact `U Vᴴ = c K` is not forced by any symmetry, for any Ω, all cells seen included. It would
  need several equations to hold at one μ.
- The robust question has a numerical answer. That question is the distance `d(μ)` of K from the
  cone of the column products, and `d(μ) > 0` excludes every width.
  - With every cell seen, `d = 0`.
  - When one cell is unseen and c K is asked at every cell, `d(μ) > 0.077` at every grid point
    from the threshold to 10⁴ if the unseen cell is (0,0), (0,1), (1,2) or (2,2), and
    `d(μ) > 0.047` if it is (0,2). These are the cells where `K = 1`.
  - If the unseen cell is (1,0), (1,1), (2,0) or (2,1) (`K = ω` or `ω²`), then `d = 0` for μ
    between about 80 and 1250.
  - With c K asked on Ω alone, `d = 0` from μ ≈ 2.4 on, for every Ω. What is excluded is the
    unseen cell's value, as in Theorem A.

Nothing here is in Lean.

## Setting

- **Task and kernel.** The task is `f(a, b) = a³ + a b = a(1 + b) mod 3`, and the kernel is
  `K_ab = ω^{f(a,b)}` with `ω = e^{2πi/3}`. Since `K Kᴴ = 3I`, K is flat.
- **Model.** The model is the factorization model `X = U Vᴴ` of
  `src/Transformer/Grokking/FlatSpectrum/Training/` with the answer-code cross-entropy `ceLoss`.
  At a seen cell `(a, b)` the logit of the answer `y` is `Re(conj(ω^y) X_ab)`.
- **Gradient at X = c K.** Each seen cell has logits `(c, −c/2, −c/2)`, with the true answer first.
  The gradient is `G = −κ K_Ω` with `κ = 1 − p_true + p_other > 0`, where `K_Ω` is K with the
  unseen cells set to 0. Since `∂L/∂U = G V` and `∂L/∂V = Gᴴ U`, a KKT point of the box
  (λ = 1 after rescaling) is a set of columns `(u_k, v_k)` with two properties:
  - each column is a *partial optimum* of `b(u, v) = Re(uᴴ K_Ω v)` on the box `[−1, 1]¹²` of
    real and imaginary parts. That is, u maximizes `b(·, v)` and v maximizes `b(u, ·)`, so every
    coordinate is at the wall of its gradient's sign or has gradient 0;
  - the products sum to `Σ_k u_k v_kᴴ = c K` on Ω.
  
  `--fill` asks for `c K` at the unseen cells too. That is the event of returning the kernel.
- **Trivial cases.**
  - For `c < 0` no columns qualify, because `b ≥ 0` at partial optima.
  - For `c = 0`, K_Ω is invertible, so the only KKT point is θ = 0.

## Method

- **Cells.** For each pattern pair in `{−1, free, +1}⁶ × {−1, free, +1}⁶`, the partial optima
  with those wall patterns form a product `P_u × P_v` of polytopes. Every column lies in such a
  *cell*, and its product `u vᴴ` is a convex combination of the cell's vertex products.
- **W and J.** Let W be the span of the directions inside all cells. A functional J that vanishes
  on W and on K is constant on each cell. Its value there is `A + B√3` with A and B rational.
  Since `Σ_k J(u_k v_kᴴ) = J(c K) = 0` and √3 is irrational, an integer number of columns
  forces `Σ_k A_k = 0`.
- **Certificate.** A pair (Y, g) with `⟨Y, p⟩ + g · A_cell ≥ 0` at every vertex product p and
  `⟨Y, K⟩ < 0` rules out every width: summed over the columns, it says `c ⟨Y, K⟩ ≥ 0`.
  `certificate` finds one by LP. It rounds the certificate to rationals with denominator 1000
  and checks it exactly in Q(√3) at every vertex product. The vertices are found in floating
  point, then recomputed from their active constraints in Q(√3) and checked exactly. W, J and
  the cell values are exact.
- **Searches.**
  - `search` builds a KKT point with product exactly c K from *families* whose J value is 0. A
    family is one side fixed at a vertex, with the other side free in its polytope of partners.
  - `near` minimizes `‖Σ u vᴴ − c K‖₁` over the same families by MILP, at a fixed c, with a time
    limit.
  - Both programs check every point they return directly. Each column is checked to be a
    partial optimum (the violation is `‖w‖₁ − uᵀw` with `w = K_Ω v`, and the same for v), and
    the sum of the products is compared with c K.

**Limits:**

- The list of vertices comes from floating-point enumeration. Each vertex is verified exactly,
  but the completeness of the list is not proved.
- This part covers ε = 0 only. The experiments of the note use ε = 10⁻⁸; ε > 0 is the section
  *AdamW with ε > 0* below.

## Runs

| Program | Settings | What it does |
| --- | --- | --- |
| `certificate` | Ω = all; each of the 9 cells unseen, with and without `--fill` | exact cells, W, J and the integrality certificate |
| `search` | Ω = all; (0,0) and (0,2) unseen, on Ω | a KKT point with product exactly c K, from families with J = 0 |
| `near` | (0,0) unseen, `--fill`, c = 2, 5, 10, 20, 40, 120 s each | closest KKT product to c K |
| `symmetry` | Ω = all; (0,0), (1,0), (0,2) unseen; `--fill` | ε > 0: symmetries, and whether their invariant products are the line of K |
| `smooth` | Ω = all with `--fill`; each of the 9 cells unseen, with and without `--fill`; 31 values of μ from 0.3 to 10⁴; three checks with 200,000 random starts and one with 10⁶ | ε > 0: the columns at gain μ and the distance d(μ) of K from their cone |

## Findings

### Exact exclusion

| Unseen cell | cK asked on | Cells | Vertex products | dim W | J functionals | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| none | all | 4121 | 19989 | 16 of 18 | 1 | not ruled out; `search` finds a point |
| (0,0), (0,1), (1,2), (2,2) | all | 2153 | 5945 | 16 of 18 | 1 | ruled out |
| (0,0), (0,1), (1,2), (2,2) | Ω | 2153 | 5945 | 14 of 16 | 1 | ruled out |
| (1,0), (1,1), (2,0), (2,1) | all | 549 | 741 | 13 of 18 | 4 | ruled out |
| (1,0), (1,1), (2,0), (2,1) | Ω | 549 | 741 | 13 of 16 | 2 | ruled out |
| (0,2) | all | 3577 | 15953 | 16 of 18 | 1 | ruled out |
| (0,2) | Ω | 3577 | 15953 | 14 of 16 | 1 | not ruled out; none found |

The counts are given for the first cell of each row; the four cells of a row agree.

- **Exact checks.** Every rational certificate passes the exact check. Its least value over the
  vertex products is 0.933–0.999, for `⟨Y, K⟩ = −1` before rounding.
- **No exclusion without integrality.** With g = 0 the best slack is negative in every setting,
  between −0.84 and −1.07. So K lies in the cone of products of partial optima. Real
  weights, the limit of infinite width, can reach it; only the integer number of columns
  excludes it.
- **Cell (0,2).** Row 0 and column 2 of K are both all ones there. On Ω alone the LP finds no
  certificate, so a KKT point that fits c K on Ω but not at (0,2) is not excluded. `search`
  constructs none, because no family has J = 0 there.
- **J for Ω = all.** The functional is proportional to `⟨K̄, X⟩ − 3 Re X_02` (orthogonal to K),
  and 240 of the 1008 families have J = 0.
- **J for (0,0) unseen.** The functional on the seen cells is proportional to `38 K + 16 R`, with
  R the real matrix with rows (·, −2, −2), (4, 1, −5) and (4, 1, −5). No family has J = 0.

### A KKT point when every cell is seen

`search` averaged 30 relaxations (total count 1.50 at c = 1, 149 families). Scaled by 45 and
rounded, the counts admit free sides with an exact fit. The result is width 56 and
c = 37.333333 = 112/3. The free coordinates include `√3 − 1` and `√3/2 − 1`. Checked directly,
the largest violation of partial optimality is 1.2 · 10⁻¹⁵, and `‖Σ u vᴴ − c K‖₁ = 2.1 · 10⁻¹³`
against `‖c K‖₁ = 391`.

### KKT points near c K with (0,0) unseen

| c | Width | ‖Σ u vᴴ − c K‖₁ | Relative to ‖c K‖₁ | Largest KKT violation |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 3.85 | 18.4% | 1.7 · 10⁻¹⁶ |
| 5 | 8 | 2.32 | 4.4% | 1.6 · 10⁻¹² |
| 10 | 16 | 1.87 | 1.8% | 2.9 · 10⁻¹⁶ |
| 20 | 30 | 1.01 | 0.48% | 4.1 · 10⁻¹³ |
| 40 | 60 | 0.63 | 0.15% | 8.3 · 10⁻¹³ |

The distances are L1 over all nine cells, the unseen one included. They are upper bounds, since
the MILP stops at its time limit. Repeated runs vary slightly: an earlier run had 0.64% at width 30. From width 4 to 60 the log–log
slope is about −1.8. Integer combinations `Σ A_k + √3 Σ B_k` can be made as small as wanted, so only the
exact fit is excluded.

## AdamW with ε > 0

### Setting

WD13 gives the identity for a limit of AdamW with weight decay λ and ε > 0; the identity is
`decay_mul_eq_of_tendsto_adamRun` in `src/Transformer/Grokking/Protocol/AdamLimit.lean`. In
every coordinate,

```
λθ = −g/(|g| + ε).
```

- **Columns.** At X = c K, `g = −κ(c) (K_Ω V, K_Ωᴴ U)`, where
  `κ(c) = 3e^{−3c/2}/(1 + 2e^{−3c/2})` (`ceLoss` sums over the seen cells). With `ũ = λu` and
  `ṽ = λv`, every column satisfies

  ```
  ũ = ψ(μ K_Ω ṽ),   ṽ = ψ(μ K_Ωᴴ ũ),   ψ(t) = t/(1 + |t|),   μ = κ(c)/(λε),
  ```

  and `U Vᴴ = Σ ũṽᴴ/λ²`.
- **No free coordinates.** A coordinate whose gradient vanishes is 0, not free. The columns are
  the critical points of `H(ũ) + H(ṽ) − μ Re(ũᴴ K_Ω ṽ)` with `H′ = ψ⁻¹`, and they are finitely many
  for each μ.
- **What μ is.** μ is the size of the gradient against ε. Any μ is reached by some λ and ε, so a
  sweep over μ covers every choice of hyperparameters.
  - With λ = 1 and the protocol's ε = 10⁻⁸, the grid's μ from 0.6 to 10⁴ is `c` from 13.4 down
    to 6.9. Smaller c gives a larger μ.
  - Below the threshold `μ = 1/σ_max(K_Ω)` the only column is 0. The threshold is 1/√3 with every
    cell seen and 1/2 with one cell unseen (`σ_max = 2`). There no point has c > 0.

### Exact fits

The symmetries of this problem are the pairs of signed permutations (A, B) of the real
coordinates with `A K_Ω = K_Ω B` (`symmetry`).

| Setting | Symmetries | Dimension of the image of the invariant products |
| --- | ---: | ---: |
| Ω = all | 32 | 5 |
| (0,0) unseen | 8 | 9 |
| (0,2) unseen | 32 | 5 |
| (1,0) unseen | 4 | 18 |

All settings ask c K at every cell.

The image is never the line of K, so no orbit of columns sums to a multiple of K by symmetry.
An exact fit would need a nonnegative integer combination of finitely many products, which
move with μ, to lie on the line of K. That is at least four equations at a single μ. So exact
fits are not expected for any Ω, all cells seen included. The exact question stops telling the
settings apart, and the robust one below replaces it.

### The distance of K from the cone

`smooth` computes, at each μ:
- the columns: Newton's method from random starts, sign vectors and the vertices of the
  ε = 0 cells, closed under the symmetries and continued along the grid of μ;
- `d(μ) = min over w ≥ 0 of ‖Σ w_p p − K‖₁ / ‖K‖₁` over their products, on the asked cells.

If d(μ) > 0, no limit at this μ, at any width, has `‖U Vᴴ/t − K‖₁ < d(μ)‖K‖₁` for any t > 0.

Values of d(μ):

| Unseen cell | c K asked on | μ = 0.60 | 1.20 | 2.41 | 9.65 | 38.7 | 110 | 880 | 10⁴ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | all | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| (0,0), (0,1), (1,2), (2,2) | all | 0.369 | 0.125 | 0.111 | 0.105 | 0.097 | 0.078 | 0.077 | 0.077 |
| (0,2) | all | 0.334 | 0.099 | 0.111 | 0.063 | 0.051 | 0.049 | 0.048 | 0.048 |
| (1,0), (1,1), (2,0), (2,1) | all | 0.421 | 0.183 | 0.174 | 0.103 | 0.015 | 0 | 0 | 0.003 |
| (0,0), (0,1), (1,2), (2,2) | Ω | 0.250 | 0.014 | 0 | 0 | 0 | 0 | 0 | 0 |
| (0,2) | Ω | 0.211 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| (1,0), (1,1), (2,0), (2,1) | Ω | 0.257 | 0.063 | 0 | 0 | 0 | 0 | 0 | 0 |

Each row gives the values of its first cell. Its cells agree exactly at all 31 grid points, with
one exception: the (1,0) row from μ ≈ 880 on. There (1,1) has 0.002 at μ = 880 where the others
have 0, and from μ ≈ 1760 the four cells have values between 0.002 and 0.017 that differ from
cell to cell. That is where the search loses columns in this row. The row's 10⁴ entry is from the
check with 200,000 starts.

- **All cells seen.** `d = 0` at every μ above the threshold, so stationary points near c K exist
  at large width. As at ε = 0, an exact fit needs arithmetic luck.
- **c K on Ω alone.** `d = 0` from μ ≈ 2.4 on, for every unseen cell. Stationary points can fit
  the seen cells.
- **c K at every cell, unseen cell with `K = 1`.** At every grid point from the threshold to 10⁴,
  `d > 0.077` for (0,0), (0,1), (1,2) and (2,2), and `d > 0.047` for (0,2). So at these μ and
  every width, no limit comes within 7.7% (4.7%) in relative L1 of the K-ray. The excess falls on
  the unseen cell. This is Theorem A's statement for these limits.
- **Unseen cell with `K = ω` or `ω²`.** For (1,0), (1,1), (2,0) and (2,1), K is in the cone for
  μ from about 80 to 1250. With λ = 1 and ε = 10⁻⁸ that is c between 8.3 and 10.1. So nothing is
  excluded there. Above μ ≈ 1250 the grid gives `d` up to 0.017, but more starts bring it down
  (see *Checks*). The box's axes are the real and imaginary parts, so the unseen phase matters.
- **Against ε = 0.** At ε = 0 every partial optimum, a whole polytope per cell, is admissible,
  and K is in their cone. At ε > 0 the critical points are isolated. As μ grows they tend to
  one point per cell, as a barrier's central path does. For the five cells above, that finite
  set keeps K at a fixed distance. The limit ε → 0 does not commute with the question.

**Checks.**
- **Completeness.** The search is not exhaustive. A missed column can only raise d, so `d = 0` is
  certain (the weights are explicit), while `d > 0` rests on completeness. Repeated with more
  starts, the positive values held:
  - (0,0) at μ = 1000 with 10⁶ starts: 0.077440, as on the grid;
  - (0,0) at μ from 0.6 to 30 with 200,000 starts: 0.369, 0.115, 0.105 and 0.098 at μ = 0.6,
    2.2, 8.1 and 30, in line with the grid;
  - (0,2) at μ = 1000 and 10⁴ with 200,000 starts: 0.0479 and 0.0478.
- **Column counts.** The number of columns found still varies between runs (140 to 168 for (0,0)
  at μ ≈ 1000) without changing d.
- **The (1,0) row at large μ.** The grid's 0.015 at μ = 10⁴ fell to 0.003 with 200,000 starts,
  and 0.002 at 5000, so the values above μ ≈ 1250 there are not reliable.
- **Large μ.** Above μ ≈ 10⁴ double precision cannot resolve `1 − |ũ|`, and columns are lost.

**Limits.**
- This is numerical, and there is no proof of completeness.
- It is about stationary points of the limit identity. It says nothing about which ones a run
  reaches.
- It covers X = c K exactly. A neighbourhood of the K-ray is excluded only by continuity, without
  a size, if the critical points are nondegenerate.

## Reproduce

```sh
cargo build --release --offline
mkdir -p runs/certificate runs/search runs/near
target/release/certificate --types > runs/certificate/all.txt
for c in 0,0 0,1 0,2 1,0 1,1 1,2 2,0 2,1 2,2; do
  target/release/certificate $c > runs/certificate/omega-${c/,/}.txt
  target/release/certificate $c --fill > runs/certificate/fill-${c/,/}.txt
done
target/release/search > runs/search/all.txt
target/release/search 0,0 > runs/search/omega-00.txt
target/release/search 0,2 > runs/search/omega-02.txt
for c in 2 5 10 20 40; do
  target/release/near 0,0 --fill --c $c --time 120 > runs/near/fill-00-c$c.txt
done
mkdir -p runs/smooth
for c in "" 0,0 0,1 0,2 1,0 1,1 1,2 2,0 2,1 2,2; do
  target/release/symmetry $c --fill
done
target/release/smooth --fill --points 31 --from 0.3 --to 10000 > runs/smooth/fill-all.txt
for c in 0,0 0,1 0,2 1,0 1,1 1,2 2,0 2,1 2,2; do
  target/release/smooth $c --fill --points 31 --from 0.3 --to 10000 > runs/smooth/fill-${c/,/}.txt
  target/release/smooth $c --points 31 --from 0.3 --to 10000 > runs/smooth/omega-${c/,/}.txt
done
target/release/smooth 0,0 --fill --from 999 --to 1001 --points 2 --starts 1000000
target/release/smooth 0,0 --fill --from 0.6 --to 30 --points 4 --starts 200000
target/release/smooth 0,2 --fill --from 1000 --to 10000 --points 2 --starts 200000
target/release/smooth 1,0 --fill --from 5000 --to 10000 --points 2 --starts 200000
```

`certificate` takes about 7 s per setting, `search` a few minutes, and `near` its time limit.
`smooth` takes 1–3 minutes per setting on the grid; the run with 10⁶ starts takes 14 minutes.
