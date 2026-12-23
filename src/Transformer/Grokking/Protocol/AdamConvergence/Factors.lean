module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.Grokking.FlatSpectrum.Training.AdamRunCritical
public import Transformer.Grokking.FlatSpectrum.Training.FlatLoss
public import Transformer.Grokking.Protocol.AdamConvergence.Main

/-!
# AdamW converges on the factors of the table of `a / b + c`

Source: `review/flat_spectrum.md`, items WD13, WD17 and WD20; the task `(a / b + c) mod 97` of
`experiments/capri_milli_v3/README.md`. In WD20 AdamW runs on the real coordinates of a pair of
complex factors `(U, V)` (`pairCoords`) with the field `pairField G`, the coordinates of
`(G(U Vᴴ) V, G(U Vᴴ)ᴴ U)`. The results of WD20 are about a run that is assumed to converge; here
the convergence is proved.

* `coordsLoss L` is `L(U Vᴴ)` as a function of the coordinates. It is analytic when `L` is
  analytic in the entries of its matrix (`analyticAt_coordsLoss`), because the entries of `U Vᴴ` are
  polynomials in the coordinates. For a convex `L` with the continuous gradient `G` its gradient is
  `pairField G` (`gradient_coordsLoss`).
* So `adamW_converges` applies: for every width, from every start in the open box and for every
  small learning rate the factors converge, to a critical point of
  `L(U Vᴴ) + ε (Σ h(U) + Σ h(V))` (`adamW_converges_on_factors`).
* The squared loss on any set of seen questions of `a / b + c` modulo `97` is such a loss
  (`adamW_converges_on_divisionSum`).

Convergence does not say what the limit answers. The start `U = V = 0` rests at `0`, and by
`sq_mul_le_fitLoss_of_tendsto_adamRun` every limit with `U Vᴴ ≠ 0` keeps the squared loss
`(ε · decay)² / 2` or more.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum.Training Transformer.Grokking.FlatSpectrum.DivisionSum

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {L : Matrix m n ℂ → ℝ}
  {G : Matrix m n ℂ → Matrix m n ℂ}

/-- The loss `L(U Vᴴ)` as a function of the real coordinates of the factors,
`review/flat_spectrum.md`, item WD20. -/
noncomputable def coordsLoss (L : Matrix m n ℂ → ℝ)
    (point : EuclideanSpace ℝ ((m × k ⊕ n × k) × Bool)) : ℝ :=
  L (coordsU (WithLp.ofLp point) * (coordsV (WithLp.ofLp point))ᴴ)

/-- **The loss is analytic in the coordinates of the factors** when it is analytic in the entries
of its matrix: the entries of `U Vᴴ` are polynomials in the coordinates. -/
theorem analyticAt_coordsLoss
    (analytic : ∀ entries : EuclideanSpace ℂ (m × n), AnalyticAt ℝ
      (fun entries : EuclideanSpace ℂ (m × n) => L (of fun i j => entries (i, j))) entries)
    (point : EuclideanSpace ℝ ((m × k ⊕ n × k) × Bool)) :
    AnalyticAt ℝ (coordsLoss L) point := by
  have real_entry (position : (m × k ⊕ n × k) × Bool) : AnalyticAt ℝ
      (fun point : EuclideanSpace ℝ ((m × k ⊕ n × k) × Bool) => (point position : ℂ)) point :=
    (Complex.ofRealCLM.analyticAt _).comp ((EuclideanSpace.proj position :
      EuclideanSpace ℝ ((m × k ⊕ n × k) × Bool) →L[ℝ] ℝ).analyticAt point)
  have entry (position : m × k ⊕ n × k) : AnalyticAt ℝ
      (fun point : EuclideanSpace ℝ ((m × k ⊕ n × k) × Bool) =>
        (⟨point (position, false), point (position, true)⟩ : ℂ)) point := by
    simp only [Complex.mk_eq_add_mul_I]
    exact (real_entry _).fun_add ((real_entry _).fun_mul analyticAt_const)
  have product : AnalyticAt ℝ (fun (point : EuclideanSpace ℝ ((m × k ⊕ n × k) × Bool))
      (cell : m × n) => (coordsU (WithLp.ofLp point) * (coordsV (WithLp.ofLp point))ᴴ)
        cell.1 cell.2) point := by
    refine AnalyticAt.pi fun cell => ?_
    simp only [Matrix.mul_apply, conjTranspose_apply, coordsU, coordsV, of_apply]
    exact Finset.analyticAt_fun_sum _ fun column _ => (entry (Sum.inl (cell.1, column))).fun_mul
      ((Complex.conjCLE.toContinuousLinearMap.analyticAt _).comp
        (entry (Sum.inr (cell.2, column))))
  exact (analytic _).comp (((PiLp.continuousLinearEquiv 2 ℝ fun _ : m × n => ℂ).symm.analyticAt
    _).comp product)

/-- **The gradient of the loss in the coordinates of the factors is the field of WD20**, for a
convex loss `L` with the continuous gradient `G`. -/
theorem gradient_coordsLoss (first_order : ∀ X Y, L X + pairing (G X) (Y - X) ≤ L Y)
    (continuous : Continuous G)
    (analytic : ∀ entries : EuclideanSpace ℂ (m × n), AnalyticAt ℝ
      (fun entries : EuclideanSpace ℂ (m × n) => L (of fun i j => entries (i, j))) entries)
    (point : EuclideanSpace ℝ ((m × k ⊕ n × k) × Bool)) :
    gradient (coordsLoss L) point = WithLp.toLp 2 (pairField G (WithLp.ofLp point)) := by
  have smooth := (analyticAt_coordsLoss (k := k) analytic point).differentiableAt
  refine HasGradientAt.gradient ?_
  rw [hasGradientAt_iff_hasFDerivAt]
  refine smooth.hasFDerivAt.congr_fderiv ?_
  ext direction
  have line : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  have along := smooth.hasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) line (by simp)
  rw [along.unique (hasDerivAt_pairField first_order continuous (WithLp.ofLp point)
    (WithLp.ofLp direction)), InnerProductSpace.toDual_apply_apply, PiLp.inner_apply]
  exact Finset.sum_congr rfl fun position _ => by simp [mul_comm]

/-- **AdamW on a pair of factors converges** (`review/flat_spectrum.md`, items WD13, WD17 and
WD20). The loss `L` is convex with the continuous gradient `G` and analytic in the entries of its
matrix, `0 ≤ β₁, β₂ < 1`, `ε > 0`, the weight decay is positive, and the width and the warmup are
arbitrary. From every start whose real coordinates satisfy `decay · |x i| < 1`, and for
every learning rate below a positive bound, the factors converge to a pair `(U, V)`. In every
coordinate of the limit the decay balances the normalized gradient, and the limit is a critical
point of `L(U Vᴴ) + ε (Σ h(U) + Σ h(V))` along every direction `(A, B)`. -/
theorem adamW_converges_on_factors [DecidableEq n]
    (first_order : ∀ X Y, L X + pairing (G X) (Y - X) ≤ L Y) (continuous : Continuous G)
    (analytic : ∀ entries : EuclideanSpace ℂ (m × n), AnalyticAt ℝ
      (fun entries : EuclideanSpace ℂ (m × n) => L (of fun i j => entries (i, j))) entries)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : (m × k ⊕ n × k) × Bool → ℝ) (inside : ∀ position, decay * |start position| < 1) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∃ (U : Matrix m k ℂ) (V : Matrix n k ℂ),
        Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
          (fun _ => pairField G) start step).params) atTop (𝓝 (pairCoords U V)) ∧
        (∀ position, decay * pairCoords U V position =
          -(pairField G (pairCoords U V) position /
            (|pairField G (pairCoords U V) position| + eps))) ∧
        ∀ (A : Matrix m k ℂ) (B : Matrix n k ℂ),
          HasDerivAt (fun time : ℝ => adamLoss L eps decay (U + time • A) (V + time • B)) 0 0 := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := adamW_converges
    (analyticAt_coordsLoss (k := k) analytic) warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt
    eps_pos decay_pos start inside
  simp only [gradient_coordsLoss first_order continuous analytic] at converges
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨limit, tends, balance⟩ := converges rate rate_pos rate_lt
  rw [← pairCoords_coords limit] at tends balance
  exact ⟨coordsU limit, coordsV limit, tends, balance, hasDerivAt_adamLoss_of_tendsto_adamRun
    first_order continuous (h := ⟨rate, warmup, beta1, beta2, eps, decay⟩)
    ⟨rate_pos.ne', beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩ decay_pos tends⟩

/-- **AdamW converges on the table of `a / b + c` modulo `97`**: the squared loss on any set `Ω` of
seen questions, factors of any width `k`, both moments, `ε > 0`, positive decoupled weight decay
and any warmup. From every start in the open box `decay · |x i| < 1`, and for every
learning rate below a positive bound, the factors converge to a critical point of
`½ Σ_Ω |U Vᴴ - ψ(a / b + c)|² + ε (Σ h(U) + Σ h(V))`. The set `Ω` need not be learnable, and
nothing is said about the answers of the limit. -/
theorem adamW_converges_on_divisionSum (Ω : Set Question) {beta1 beta2 eps decay : ℝ}
    (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ)
    (inside : ∀ position, decay * |start position| < 1) :
    let field := pairField (k := k) fun X => mask Ω (X - answerKernel)
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
        Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ => field)
          start step).params) atTop (𝓝 (pairCoords U V)) ∧
        (∀ position, decay * pairCoords U V position =
          -(field (pairCoords U V) position / (|field (pairCoords U V) position| + eps))) ∧
        ∀ (A : Matrix Pair k ℂ) (B : Matrix (ZMod 97) k ℂ), HasDerivAt (fun time : ℝ =>
          adamLoss (fitLoss Ω answerKernel) eps decay (U + time • A) (V + time • B)) 0 0 :=
  adamW_converges_on_factors (fitLoss_first_order Ω answerKernel)
    (continuous_mask_sub Ω answerKernel) (analyticAt_fitLoss Ω answerKernel) warmup beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos start inside

/-! The witnesses: the squared loss of the `1 × 1` kernel `1` at width `1`; and the whole table of
`a / b + c` at width `97` with the source's moment decays, warmup and `ε`, weight decay `1`, from
the start with all coordinates `1/2`. -/

example := analyticAt_coordsLoss (k := Fin 1)
  (analyticAt_fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 1) 0

example := gradient_coordsLoss (k := Fin 1)
  (fitLoss_first_order (Set.univ : Set (Fin 1 × Fin 1)) 1) (continuous_mask_sub Set.univ 1)
  (analyticAt_fitLoss Set.univ 1) 0

example := adamW_converges_on_factors (k := Fin 1)
  (fitLoss_first_order (Set.univ : Set (Fin 1 × Fin 1)) 1) (continuous_mask_sub Set.univ 1)
  (analyticAt_fitLoss Set.univ 1) (beta1 := 0) (beta2 := 0) (eps := 3 / 8) (decay := 1) 0 le_rfl
  one_pos le_rfl one_pos (by norm_num) one_pos (fun _ => 1 / 2) fun _ => by norm_num

example := adamW_converges_on_divisionSum Set.univ (k := Fin 97) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos (fun _ => 1 / 2) fun _ => by norm_num

end Transformer.Grokking.Protocol.AdamConvergence
