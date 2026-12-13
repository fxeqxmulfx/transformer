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
support Theorem A for AdamW. Nothing here is in Lean.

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
- Only ε = 0 is covered. The experiments of the note use ε = 10⁻⁸. At ε > 0 the limit satisfies
  WD13's identity, and there are no free coordinates.

## Runs

| Program | Settings | What it does |
| --- | --- | --- |
| `certificate` | Ω = all; each of the 9 cells unseen, with and without `--fill` | exact cells, W, J and the integrality certificate |
| `search` | Ω = all; (0,0) and (0,2) unseen, on Ω | a KKT point with product exactly c K, from families with J = 0 |
| `near` | (0,0) unseen, `--fill`, c = 2, 5, 10, 20, 40, 120 s each | closest KKT product to c K |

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
```

`certificate` takes about 7 s per setting, `search` a few minutes, and `near` its time limit.
