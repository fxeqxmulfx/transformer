import Transformer.Grokking.Protocol.AdamConvergence.Box

/-!
# Lemma statements for the convergence of full-batch AdamW (target T5, `target_adamW`)

Group A is for the track `adam-descent`, group B for the track `perturbed-descent`, group C for
the track `adam-lojasiewicz`. `AdamInterfaceUse.lean` proves that they imply T5. The objects
(`adamPath`, `adamDirection`, `geometricMemory`, `penalizedLoss`, `penalizedGradient`,
`closedBox`, `decayBox`) and the facts about them are in
`src/Transformer/Grokking/Protocol/AdamConvergence`.

Write `x t` for `adamPath … t`, `F` for `penalizedLoss`, `d t = dist (x (t + 1)) (x t)`, `M t` for
`geometricMemory ratio x t` with `ratio = max β₁ √β₂`, `u i = decay · x i + φ (g i)` for the
direction of the update with exact moments, and `s = ∇F (x t)`.
-/

open Filter Topology
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence
open scoped NNReal

namespace AdamInterface

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {beta1 beta2 eps decay radius bound : ℝ}

/-! ## Group A: the run -/

/-- A1, the invariant box. Let `G` bound the gradient on the box `|x i| ≤ 1 / decay`, which is
compact. Then `radius` is the larger of `max |start i|` and `(G / (G + ε) + 1) / (2 decay)`. -/
theorem target_exists_radius (analytic : ∀ point, AnalyticAt ℝ loss point) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) {start : ι → ℝ}
    (inside : ∀ coordinate, decay * |start coordinate| < 1) :
    ∃ radius bound : ℝ, decay * radius < 1 ∧ (∀ coordinate, |start coordinate| ≤ radius) ∧
      0 ≤ bound ∧ bound / (bound + eps) < decay * radius ∧
      ∀ point ∈ closedBox ι radius, ∀ coordinate, |gradient loss point coordinate| ≤ bound := by
  sorry

/-- A2, the moment error. Let `m̂ t` be the corrected first moment after update `t + 1`. From
`m̂ (t + 1) - g (t + 1) = β₁ (1 - β₁ᵗ⁺¹) / (1 - β₁ᵗ⁺²) · (m̂ t - g (t + 1))` the error
`e t = |m̂ t - g t|` satisfies `e (t + 1) ≤ β₁ (e t + K d t)`, `e 0 = 0`: this is the recursion of
`geometricMemory β₁`. The root of the corrected second moment is a weighted Euclidean norm of
the past gradients, and the triangle inequality gives the same recursion with `√β₂`. The weights
sum to `1`, so the start leaves no further term. The quotient changes by at most
`(|m̂ - g| + |√v̂ - |g||) / ε`. -/
theorem target_adamDirection_error {hyper : Hyper} (regular : hyper.Regular) {start : ι → ℝ}
    {region : Set (EuclideanSpace ℝ ι)} {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness (gradient loss) region) {step : ℕ}
    (visited : ∀ past ≤ step, adamPath hyper loss start past ∈ region) (coordinate : ι) :
    |adamDirection hyper loss start (step + 1) coordinate -
        normalizedSlope hyper.eps (gradient loss (adamPath hyper loss start step) coordinate)| ≤
      2 * smoothness / hyper.eps * geometricMemory
        (momentMemoryRatio hyper.beta1 hyper.beta2) (adamPath hyper loss start) step := by
  sorry

/-- A3, box invariance. While the path is in the box every step is at most
`rate · √card · (decay · radius + bound / ε)`, so by `geometricMemory_le` and A2 the direction is
within `rate · constant` of `φ (g i)`, hence at most `decay · radius` for a small rate, and
`|x i| (1 - rateₜ decay) + rateₜ decay radius ≤ radius`. -/
theorem target_path_mem_closedBox (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {start : ι → ℝ} {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness (gradient loss) (closedBox ι radius))
    (start_le : ∀ coordinate, |start coordinate| ≤ radius)
    (bound_nonneg : 0 ≤ bound) (room : bound / (bound + eps) < decay * radius)
    (bounded : ∀ point ∈ closedBox ι radius, ∀ coordinate,
      |gradient loss point coordinate| ≤ bound) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ step,
      adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start step ∈ closedBox ι radius := by
  sorry

/-- A4, descent of the Lyapunov function and the bound of its gradient, after warmup and for
every start whose path stays in the box. With `E M` the bound of the moment error in norm
(`E = 2 K √card / ε`), `‖s‖ ≤ ‖u‖ / c` with `c = ε / (M₀ + ε)²` (`abs_totalSlope_le`),
`⟪s, u⟫ ≥ ε ‖u‖²` (`eps_mul_sq_direction_le`) and `L` the Lipschitz constant of `∇F` on the box:
`decrease = ε / 8`, `perturbation = E² (ε / 2 + 1 / (2 ε c²))`, `factor = max 1 E / c`, for
`rate ≤ ε / (4 L)`. -/
theorem target_path_descent (analytic : ∀ point, AnalyticAt ℝ loss point) (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (radius_lt : decay * radius < 1) :
    ∃ decrease > 0, ∃ perturbation ≥ 0, ∃ factor ≥ 0, ∃ rateBound > 0,
      ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
        let path := adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start
        let memory := geometricMemory (momentMemoryRatio beta1 beta2) path
        (∀ step, path step ∈ closedBox ι radius) → ∀ step, warmup < step →
          penalizedLoss loss eps decay (path (step + 1)) ≤
            penalizedLoss loss eps decay (path step) -
              decrease / rate * dist (path (step + 1)) (path step) ^ 2 +
              perturbation * rate * memory step ^ 2 ∧
          ‖penalizedGradient loss eps decay (path step)‖ ≤
            factor * (dist (path (step + 1)) (path step) / rate + memory step) := by
  sorry

/-! ## Group B: the abstract theorem -/

/-- B, descent up to a geometric memory. For `κ` strictly between `perturbation / (1 - ratio)` and
`decrease (1 - ratio)` the energy `V t = F (x t) + κ (M t)²` falls by a multiple of
`(d t)² + (M t)²`, because `ratio² (M + d)² ≤ ratio M² + ratio² d² / (1 - ratio)`. So `d` and `M`
tend to `0` and `V` to the energy of any cluster point. There the Łojasiewicz inequality with an
exponent in `[1/2, 1)` bounds `(V t - V ∞) ^ θ` by a multiple of `d t + M t`, and the concavity of
`v ↦ v ^ (1 - θ)` gives finite length. -/
theorem target_tendsto_of_perturbed_descent {space : Type*} [MetricSpace space]
    {region : Set space} (compact : IsCompact region) {energy slope : space → ℝ}
    (energy_continuous : ContinuousOn energy region) (slope_continuous : ContinuousOn slope region)
    (slope_nonneg : ∀ point ∈ region, 0 ≤ slope point)
    (lojasiewicz : ∀ point ∈ region, ∃ exponent, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ ∃ constant,
      ∀ᶠ nearby in 𝓝[region] point,
        |energy nearby - energy point| ^ exponent ≤ constant * slope nearby)
    {path : ℕ → space} (path_mem : ∀ step, path step ∈ region) {memory : ℕ → ℝ}
    {ratio decrease perturbation factor : ℝ} (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1)
    (memory_nonneg : ∀ step, 0 ≤ memory step)
    (memory_succ : ∀ step, memory (step + 1) ≤
      ratio * (memory step + dist (path (step + 1)) (path step)))
    (perturbation_nonneg : 0 ≤ perturbation)
    (absorbed : perturbation < decrease * (1 - ratio) ^ 2)
    (descent : ∀ step, energy (path (step + 1)) ≤ energy (path step) -
      decrease * dist (path (step + 1)) (path step) ^ 2 + perturbation * memory step ^ 2)
    (slope_le : ∀ step, slope (path step) ≤
      factor * (dist (path (step + 1)) (path step) + memory step)) :
    ∃ limit ∈ region, Tendsto path atTop (𝓝 limit) ∧ slope limit = 0 := by
  sorry

/-! ## Group C: the Łojasiewicz inequality of the Lyapunov function -/

/-- C. On each closed orthant that contains `point` the penalty is the restriction of a function
analytic at `point`, so `analytic_gradient_inequality` applies there; the exponent is raised to
the largest one and to at least `1/2`, which `|F x - F point| ≤ 1` allows. -/
theorem target_penalizedLoss_lojasiewicz (decay_pos : 0 < decay) {point : EuclideanSpace ℝ ι}
    (analytic : AnalyticAt ℝ loss point) (inside : point ∈ decayBox ι decay) :
    ∃ exponent, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ ∃ constant, ∀ᶠ nearby in 𝓝 point,
      |penalizedLoss loss eps decay nearby - penalizedLoss loss eps decay point| ^ exponent ≤
        constant * ‖penalizedGradient loss eps decay nearby‖ := by
  sorry

end AdamInterface
