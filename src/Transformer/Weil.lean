module

public import Transformer.Weil.HasseDeriv
public import Transformer.Weil.Independence
public import Transformer.Weil.IndependenceRoot
public import Transformer.Weil.Auxiliary
public import Transformer.Weil.LinearSystem
public import Transformer.Weil.Stepanov
public import Transformer.Weil.Hyperelliptic
public import Transformer.Weil.TracePoly
public import Transformer.Weil.TraceIndependence
public import Transformer.Weil.TraceSystem
public import Transformer.Weil.TraceStepanov
public import Transformer.Weil.ArtinSchreier
public import Transformer.Weil.Transfer
public import Transformer.Weil.PowerSums
public import Transformer.Weil.RootSum
public import Transformer.Weil.LFunction
public import Transformer.Weil.Divisors
public import Transformer.Weil.NewtonIdentity
public import Transformer.Weil.FrobeniusOrbit
public import Transformer.Weil.FieldSum
public import Transformer.Weil.Rationality
public import Transformer.Weil.WeilBound
public import Transformer.Weil.MulWeight
public import Transformer.Weil.MulMod
public import Transformer.Weil.NormSum
public import Transformer.Weil.QuadraticUnit
public import Transformer.Weil.QuadraticWeil
public import Transformer.Weil.PowIndependence
public import Transformer.Weil.PowSystem
public import Transformer.Weil.PowStepanov
public import Transformer.Weil.PowBound
public import Transformer.Weil.PowCharSum
public import Transformer.Weil.PowWeil
public import Transformer.Weil.PowRoot
public import Transformer.Weil.PowUnit
public import Transformer.Weil.PowExtension
public import Transformer.Weil.PowWeilRoot
public import Transformer.Weil.RadicalUnit
public import Transformer.Weil.PowRadical
public import Transformer.Weil.Hyperbola
public import Transformer.Weil.EvenQuartic
public import Transformer.Weil.TwoVariable

/-!
# Stepanov's method for `y² = f(x)` and `y^p − y = f(x)`

Over a finite field `F` of odd order `q`, for `f ∈ F[X]` of degree `m` with a root of odd
multiplicity in some extension (odd `m` suffices), Stepanov's method counts the points with
`f(x)^{(q−1)/2} = a` with an auxiliary polynomial `R = ∑_{j < J} (r_j + s_j f^{(q−1)/2}) X^{q j}`
that vanishes to order `ℓ` at each of them:

* `HasseDeriv`: Hasse derivatives; `X^{q j}` passes through `E^{(k)}` for `k < q`, and vanishing
  to order `ℓ` on `S` forces `ℓ |S| ≤ deg R`;
* `Independence`: `R ≠ 0` unless every `r_j`, `s_j` is `0`, for `deg r_j, deg s_j < K` with
  `m + 2K ≤ q + 1`, when `f(X) R(X, Y)² = f(Y) S(X, Y)²` forces `S = 0`, as for odd `m`;
* `IndependenceRoot`: it does for `f` with a root of odd multiplicity, and `f = P^e Q` with `P`
  irreducible, `e` odd and `P ∤ Q` has one over every extension of a perfect field;
* `Auxiliary`: at a point with `f(x)^{(q−1)/2} = a`, `f^k E^{(k)} R` takes the value of a
  polynomial `T_k`, linear in the `r_j`, `s_j`;
* `LinearSystem`: Siegel's lemma makes every `T_k`, `k < ℓ`, vanish when
  `ℓ (K + J + (ℓ − 1)(m − 1)) < 2 J K`;
* `Stepanov`: then `ℓ · #{x : f(x)^{(q−1)/2} = a} ≤ K − 1 + m (q − 1)/2 + q (J − 1)`;
* `Hyperelliptic`: for `q ≥ 64` and `8 m ≤ q`, `#{x : f(x)^{(q−1)/2} = a} ≤ q/2 + 3 m √q`,
  `|∑_x χ₂(f(x))| ≤ 7 m √q` and `|#{(x, y) : y² = f(x)} − q| ≤ 7 m √q`.

For `q = p^ν` and `f` of degree `m ≥ 1` prime to `p`, the same method counts the points with
`Tr(f(x)) = c` through the trace polynomial `g = T_ν(f) = ∑_{k < ν} f^{p^k}` and
`R = ∑_{i < p, j < J} r_{ij} g^i X^{q j}`:

* `TracePoly`: `g(x) = Tr(f(x))`, `deg g = m p^{ν − 1}`, and on `{g = c}` every
  `E^{(b)}(g^i)` agrees with a polynomial of degree `≤ (m − 1) b`;
* `TraceIndependence`: `R ≠ 0` unless every `r_{ij}` is `0`, for `deg r_{ij} < K ≤ p^{ν − 1}`;
* `TraceSystem`: on `{g = c}`, `E^{(k)} R` takes the value of a polynomial `T_k`, linear in the
  `r_{ij}`, of degree `< K + J + (m − 1)(ℓ − 1)`;
* `TraceStepanov`: if `ℓ (K + J + (m − 1)(ℓ − 1)) < p J K`, then
  `ℓ · #{x : g(x) = c} ≤ K − 1 + (p − 1) m p^{ν − 1} + q (J − 1)`;
* `ArtinSchreier`: for `q ≥ 5`, `#{x : Tr(f(x)) = c} ≤ q/p + 4 m √q`, and
  `|∑_x ψ(Tr f(x))| ≤ 4 p m √q` for a nontrivial additive character `ψ` of `𝔽_p`.

Weil's bound `|∑_{x ∈ 𝔽_p} ψ(f(x))| ≤ (m − 1) √p`, through the `L`-function of
`y^p − y = f(x)`:

* `Transfer`: if `‖∑_{ω ∈ s} ω^n‖ ≤ M R^n` for every large `n`, then every `ω ∈ s` has
  `‖ω‖ ≤ R`;
* `PowerSums`: the power sums `p_j = ∑_i β_i^j` of the roots of `g`, from its coefficients as
  those of `−X A′/A` (`A` the reverse of `g`): Newton's recursion, `p_j(g h) = p_j(g) + p_j(h)`,
  `p_j(X − β) = β^j`;
* `RootSum`: `∑_i f(β_i) = ∑_j f_j p_j(g)` without a splitting field; adding `t X^{n − m}` to a
  monic `g` of degree `n ≥ m = deg f` moves it by `−m f_m t`;
* `LFunction`: a weight `w` multiplicative on the monic polynomials and the coefficients
  `c_n = ∑_{g monic, deg g = n} w(g)` of its `L`-function, `c_0 = 1`; for the weight
  `w(g) = ψ(∑_i f(β_i))` of `y^p − y = f(x)`, `c_n = 0` for `n ≥ m` when `ψ ≠ 1` and `m` is prime
  to `p`;
* `Divisors`: for monic `g` of degree `≤ N`, `∑_{P^e ∣ g} deg P = deg g` over monic irreducible
  `P` and `1 ≤ e ≤ N`, and `∑_{deg g = n, P^e ∣ g} w(g) = w(P)^e c_{n − e deg P}`;
* `NewtonIdentity`: `n c_n = ∑_{1 ≤ d ≤ n} S_d c_{n − d}`, with
  `S_d = ∑_{e deg P = d} deg P · w(P)^e`;
* `FrobeniusOrbit`: for `x` in an extension `L` of degree `d`, with minimal polynomial `P` of
  degree `k`, `P = ∏_{i < k} (X − x^{q^i})` and `Tr_{L/K} f(x) = (d/k) ∑_i f(β_i)`;
* `FieldSum`: `∑_{x ∈ L} F(x) = S_d` for `L` of degree `d` when `F(x) = w(P)^{d/k}` for the `x`
  with minimal polynomial `P` of degree `k`; so `S_d = ∑_{x ∈ L} ψ(Tr_{L/K} f(x))`;
* `Rationality`: if `c_n = 0` for `n ≥ m`, `L^*(X) = ∑_{k < m} c_k X^{m − 1 − k}` is monic of
  degree `m − 1` and `S_n = −∑_ω ω^n` over its roots `ω ∈ ℂ` for `n ≥ 1`; so a bound
  `|S_d| ≤ M R^d` for all large `d` gives `|ω| ≤ R` and `|S_1| ≤ (m − 1) R`;
* `WeilBound`: `ArtinSchreier` over the fields with `p^d` elements bounds `|S_d|` by
  `4 p m √p^d`, so `|∑_{x ∈ 𝔽_p} ψ(f(x))| = |S_1| ≤ (m − 1) √p`.

The same `L`-function machinery for `χ(f(x))`, `χ` a multiplicative character:

* `MulWeight`: the weight `w(g) = χ(Res(g, f))`, and `c_n = 0` for `n ≥ m` when `χ(t)^m ≠ 1` for
  some `t ≠ 0`: `g ↦ g + (t − 1)(g mod f)` permutes the monics of degree `n` and multiplies
  `Res(g, f)` by `t^m`;
* `MulMod`: `c_n = 0` for `n ≥ m` also when `χ(Res(f, u)) ≠ χ(λ)^N` for some `u` prime to `f`
  with `deg u ≤ N`, `λ` the leading coefficient of `f`: `g ↦ g + ((u g) mod f − g mod f)` permutes
  the monics of degree `n` and `λ^N Res(f, g') = Res(f, u) Res(f, g)`;
* `NormSum`: `N_{L/K} f(x) = Res(P, f)^{d/k}` for `x` with minimal polynomial `P` of degree `k`,
  so `S_d = ∑_{x ∈ L} χ(N_{L/K} f(x))`;
* `QuadraticUnit`: Euler's criterion `χ_L(y) = χ₂(N_{L/𝔽_p} y)`; for `f` not a constant times
  a square, `f = P^e Q` with `e` odd and `P ∤ Q`, and `u ≡ v` modulo `P`, `u ≡ 1` modulo `Q`,
  with `v(α)` a non-square in `𝔽_p[X]/(P)`, has `χ₂(Res(f, u)) = −χ₂(λ)^N`, so `c_n = 0` for
  `n ≥ m`;
* `QuadraticWeil`: for the Legendre symbol `χ₂` and `f` not a constant times a square (odd `m`
  in particular), `χ_L(y) = χ₂(N_{L/𝔽_p} y)` and `IndependenceRoot` let `Hyperelliptic` bound
  `|S_d|` by `7 m √p^d` over the fields with `p^d` elements, `c_n = 0` for `n ≥ m`, and
  `|∑_{x ∈ 𝔽_p} χ₂(f(x))| ≤ (m − 1) √p`.

Stepanov's method for `y^d = f(x)`, `d c + 1 = q` and `d` prime to `m = deg f`, with
`R = ∑_{i < d, j < J} r_{ij} f^{c i} X^{q j}`:

* `PowIndependence`: `R ≠ 0` unless every `r_{ij}` is `0`, for `deg r_{ij} < K` with
  `d (K − 1) + (d − 1) m < q`: the nonzero terms have distinct degrees;
* `PowSystem`: at a point with `f(x)^c = a`, `f^k E^{(k)} R` takes the value of
  `T_k = ∑_{i,j} a^i σ_k^{(i)}(r_{ij}) X^j`, linear in the `r_{ij}`, of degree
  `< K + J + (ℓ − 1)(m − 1)` for `k < ℓ ≤ c + 1`;
* `PowStepanov`: for `a ≠ 0`, `ℓ · #{x : f(x)^c = a} ≤ K − 1 + (d − 1) c m + q (J − 1)`;
* `PowBound`: with `ℓ = ⌊√q⌋`, `K = ⌊(q − (d − 1) m)/d⌋`, `J = ⌊ℓ/d⌋ + 2 m`, for `q ≥ 64`,
  `8 d m ≤ q` and `d² ≤ q`: `#{x : f(x)^c = a} ≤ q/d + 4 m √q`;
* `PowCharSum`: for `χ` with `χ^d = 1`, `d ≥ 2`, and `χ(u) = 1 ⇒ u^c = 1`, each fiber of
  `x ↦ χ(f(x))` lies in such a level set, so `‖∑_x χ(f(x))‖ ≤ 5 d m √q`;
* `PowWeil`: for `χ ≠ 1` of order `d` on `𝔽_p`, `χ_L = χ ∘ N_{L/𝔽_p}` on the field `L` with
  `p^k` elements has `χ_L^d = 1` and `χ_L(u) = 1 ⇒ u^c = 1` for `d c + 1 = p^k`, so
  `PowCharSum` bounds `|S_k|` by `5 d m √p^k`; `χ^m ≠ 1` gives `c_n = 0` for `n ≥ m`, and
  `|∑_{x ∈ 𝔽_p} χ(f(x))| ≤ (m − 1) √p` for `d` prime to `m`.

A root of multiplicity prime to the order replaces `d` prime to `m`:

* `PowRoot`: for `f = (X − α)^e G`, `G(α) ≠ 0`, `e` prime to `d`, the substitution
  `x = α + 1/y` turns `∑_x χ(f(x))` into `∑_y χ(f̃(y))`, `f̃ = X^N f(α + 1/X)` of degree `N − e`
  prime to `d` for `d ∣ N > m`, and `PowCharSum` bounds it by `5 d N √q`;
* `PowUnit`: for `f = P^e Q`, `P` monic irreducible, `P ∤ Q` and `χ^e ≠ 1`, a unit `u` modulo `f`
  with `χ(Res(f, u)) ≠ χ(λ)^N`, through the surjective norm of `𝔽_p[X]/(P)`, gives `c_n = 0`
  for `n ≥ m` (`MulMod`), even when `d ∣ m`;
* `PowExtension`: `P` has a simple root in the field with `p^k` elements for `deg P ∣ k`, and
  bounds on `S_k` for these `k` alone suffice for `Rationality`;
* `PowWeilRoot`: `|∑_{x ∈ 𝔽_p} χ(f(x))| ≤ (m − 1) √p` for `χ ≠ 1` of order `d` and `f = P^e Q`
  with `P` monic irreducible, `P ∤ Q` and `e` prime to `d`; `d` may share a factor with `m`.

Only the roots of `f` count, not their multiplicities:

* `RadicalUnit`: the weight of `f = P^e Q` sees `g` modulo `P Q`, so a unit `u` modulo `P Q` with
  `χ(Res(f, u)) ≠ χ(λ)^N` gives `c_n = 0` for `n ≥ deg (P Q)`;
* `PowRadical`: `|∑_{x ∈ 𝔽_p} χ(f(x))| ≤ (deg (P Q) − 1) √p` under the hypotheses of
  `PowWeilRoot`;
* `Hyperbola`: `|∑_μ φ(μ) η(a ((μ + b)² − δ))| ≤ 2 √p` for `φ ≠ 1`, `η` the Legendre symbol and
  `δ ≠ 0`, by the points `((s + δ/s)/2, (δ/s − s)/2)` of `w² = v² − δ` and `PowRadical` at
  `X^{p − 2} (X² − 2 b X + δ)`;
* `EvenQuartic`: `|∑_ν χ(ν) η(a ((ν² + b)² − δ))| ≤ 4 √p` for every `χ`: `0` for `χ(−1) = −1`, and
  for `χ = ψ²` the sum over `μ = ν²` is `∑_μ ψ(μ) η(G(μ)) + ∑_μ (ψ η)(μ) η(G(μ))`.

Two variables:

* `TwoVariable`: for polynomials `P_u` of degree at most `d ≥ 1`, one for each `u ∈ s`,
  `|∑_{u ∈ s} ∑_x χ₂(P_u(x))| ≤ #s (d − 1) √p + p · #{u ∈ s | P_u = c g²}` by `QuadraticWeil` on
  every fiber; for a bivariate `F(u, x)` the fibers are `F(u, ·)`.

The proofs are written from the mathematics (S. A. Stepanov, 1969; W. M. Schmidt, *Equations
over Finite Fields*, Ch. I); no other formalization is used.
-/
