module

public import Transformer.CapriMilli.Wide.StageSaddle

/-!
# A stage of the much wider Capri-Milli: the balance of the weight decay at a resting point

Target T9b. At a critical point the weight decay is balanced by the questions (`decay_mul_sq_eq`),
and RMSNorm weakens this balance as the products grow: along a product the write changes
`root² / eps` times slower. Two bounds for the contribution of one question, one with the factor
`eps / root²`, one with the factor `decay ‖down‖ root`, give together
(`contribution_cube_le`, `decay_mul_sq_square_le`)

`(decay ‖down‖²)² ≤ restConstant · decay`.

So `decay ‖down‖²` tends to `0` with the decay, although `‖down‖` itself may grow without bound, and
no compactness is needed.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

/-- The constant of the balance: the numbers of questions and channels, a bound `dualBound` of the
squared dual rows, `eps`, and a bound of the squared slopes. -/
noncomputable def restConstant (questions channels dualBound eps slopeSquare : ℝ) : ℝ :=
  questions ^ 2 * dualBound * channels * eps * (√slopeSquare * √channels)

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]
  {features : question → unit → ℝ} {eps scale decay : ℝ} {base : question → channel → ℝ}
  {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)}

/-- **The contribution of one question to the balance**, from two bounds at once. -/
theorem contribution_cube_le [Nonempty channel] (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {dual : question → unit → ℝ} (dual_eq : ∀ item, features item ⬝ᵥ dual item = 1 ∧
      ∀ other ≠ item, features other ⬝ᵥ dual item = 0)
    {dualBound : ℝ} (dual_le : ∀ item, dual item ⬝ᵥ dual item ≤ dualBound)
    (rests : gradient (stageLoss eps scale decay features base rows target) down = 0)
    (item : question) :
    |costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
        normalizedChange eps (product features down item) (product features down item)| ^ 3 ≤
      restConstant (Fintype.card question) (Fintype.card channel) dualBound eps
        (slopeBound scale rows) * decay * (decay * ‖down‖ ^ 2) := by
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have root_pos := rootSize_pos (product features down item) eps_pos
  have first := abs_costSlope_normalizedChange_le eps_pos decay_pos dual_eq rests item
    (product features down item)
  have second := dotProduct_normalizedChange_self (product features down item)
    (costSlope scale rows (base item) (target item) (written eps features down item)) eps_pos
  have slope_le := costSlope_square_le scale rows (base item) (target item)
    (written eps features down item)
  have write_le : written eps features down item ⬝ᵥ written eps features down item ≤
      Fintype.card channel := by
    refine (dotProduct_rmsNorm_self (product features down item) eps_pos).trans_le ?_
    have : 0 ≤ eps / rootSize eps (product features down item) ^ 2 := by positivity
    nlinarith
  have length_le := dotProduct_self_le (product features down item) eps_pos
  have dual_nonneg := dotProduct_self_nonneg (dual item)
  have vector_nonneg := dotProduct_self_nonneg (product features down item)
  have bound_nonneg : 0 ≤ dualBound := dual_nonneg.trans (dual_le item)
  change _ = _ * (_ ⬝ᵥ written eps features down item) at second
  set slope := costSlope scale rows (base item) (target item) (written eps features down item)
  set vector := product features down item
  set root := rootSize eps vector
  set contribution := slope ⬝ᵥ normalizedChange eps vector vector
  have far : |contribution| ≤
      eps / root ^ 2 * (√(slopeBound scale rows) * √(Fintype.card channel)) := by
    rw [second, abs_mul, abs_of_pos (by positivity)]
    gcongr
    exact (abs_dotProduct_le _ _).trans (by gcongr)
  have near : |contribution| ^ 2 ≤ (Fintype.card question * decay * ‖down‖) ^ 2 * dualBound *
      (Fintype.card channel * root ^ 2) := by
    refine (pow_le_pow_left₀ (abs_nonneg _) first 2).trans ?_
    rw [mul_pow, mul_pow, Real.sq_sqrt dual_nonneg, Real.sq_sqrt vector_nonneg]
    gcongr
    exact dual_le item
  calc |contribution| ^ 3 = |contribution| ^ 2 * |contribution| := by ring
    _ ≤ (Fintype.card question * decay * ‖down‖) ^ 2 * dualBound *
        (Fintype.card channel * root ^ 2) *
          (eps / root ^ 2 * (√(slopeBound scale rows) * √(Fintype.card channel))) := by gcongr
    _ = _ := by
      rw [restConstant]
      field_simp

/-- **The weight decay times the squared matrix vanishes with the decay** at every critical point:
its square is at most a constant times the decay. -/
theorem decay_mul_sq_square_le [Nonempty channel] (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {dual : question → unit → ℝ} (dual_eq : ∀ item, features item ⬝ᵥ dual item = 1 ∧
      ∀ other ≠ item, features other ⬝ᵥ dual item = 0)
    {dualBound : ℝ} (dual_le : ∀ item, dual item ⬝ᵥ dual item ≤ dualBound) [Nonempty question]
    (rests : gradient (stageLoss eps scale decay features base rows target) down = 0) :
    (decay * ‖down‖ ^ 2) ^ 2 ≤ restConstant (Fintype.card question) (Fintype.card channel) dualBound
      eps (slopeBound scale rows) * decay := by
  have questions : (0 : ℝ) < Fintype.card question := by exact_mod_cast Fintype.card_pos
  have balance := decay_mul_sq_eq eps_pos rests
  have cubes := contribution_cube_le (scale := scale) (base := base) (rows := rows)
    (target := target) eps_pos decay_pos dual_eq dual_le rests
  set contribution : question → ℝ := fun item =>
    costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
      normalizedChange eps (product features down item) (product features down item)
  set energy := decay * ‖down‖ ^ 2 with energy_def
  obtain ⟨item, -, large⟩ : ∃ item ∈ Finset.univ, energy ≤ |contribution item| := by
    refine Finset.exists_le_of_sum_le Finset.univ_nonempty ?_
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, balance, mul_div_cancel₀ _ questions.ne',
      ← Finset.sum_neg_distrib]
    exact Finset.sum_le_sum fun item _ => neg_le_abs _
  have energy_nonneg : 0 ≤ energy := by positivity
  have cube := (pow_le_pow_left₀ energy_nonneg large 3).trans (cubes item)
  rcases energy_nonneg.eq_or_lt with zero | energy_pos
  · rw [← zero, zero_pow two_ne_zero, restConstant]
    have := (dotProduct_self_nonneg (dual item)).trans (dual_le item)
    positivity
  · refine le_of_mul_le_mul_right ?_ energy_pos
    calc energy ^ 2 * energy = energy ^ 3 := by ring
      _ ≤ _ := cube

/-! The witnesses: the critical point `0` of the loss with equal class rows. -/

example (item : Fin 2) := contribution_cube_le (by norm_num) (by norm_num) witness_dual
  witness_dual_le witness_rests item

example := decay_mul_sq_square_le (by norm_num) (by norm_num) witness_dual witness_dual_le
  witness_rests

end Transformer.CapriMilli.Wide
