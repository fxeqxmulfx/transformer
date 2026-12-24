module

public import Transformer.CapriMilli.Wide.StageDual
public import Transformer.Landscape.SaddleAvoidance.SecondOrderCritical

/-!
# A stage of the much wider Capri-Milli: a write along its slope is a strict saddle

Target T9b, the second-order part. Suppose that at a critical point of the loss the cross-entropy of
a question grows along its own write, so a shorter write would be better. RMSNorm hides the length
of the product, but the length still matters through a detour: a direction `ℓ` orthogonal to the
product `z` makes `z + t ℓ` longer, and the part of the write along `z` shrinks by the factor
`root(z) / root(z + t ℓ) ≈ 1 - t² / (2 C root²)`. The cross-entropy sees this shrinking alone when
`ℓ` gives every class the same score, and such an `ℓ` exists because there are more channels than
classes (`exists_blind`). So the second derivative of the loss in this direction is

`-(slope · write) / (questions · C · root²) + decay ‖dual item‖²`

(`inner_fderiv_gradient_blind`). Where the critical point is no strict saddle it is not negative,
and the slope points along the write by at most a multiple of `decay · root²`
(`costSlope_dotProduct_written_le`).
-/

@[expose] public section

open Filter Topology
open Transformer.Landscape.SaddleAvoidance (IsStrictSaddle contDiff_gradient
  isStrictSaddle_of_inner_neg not_isStrictSaddle_of_isLocalMin)

namespace Transformer.CapriMilli.Wide

/-- A product of the variable with a function continuous at `0` has at `0` the derivative that is
the value of the function. -/
theorem hasDerivAt_mul_of_continuousAt {factor : ℝ → ℝ} (continuous : ContinuousAt factor 0) :
    HasDerivAt (fun time => time * factor time) (factor 0) 0 := by
  rw [hasDerivAt_iff_tendsto_slope_zero]
  refine (continuous.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with time nonzero
  rw [zero_add, zero_mul, sub_zero, smul_eq_mul, inv_mul_cancel_left₀ nonzero]

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]
  {features : question → unit → ℝ} {eps scale decay : ℝ} {base : question → channel → ℝ}
  {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)}

/-- **The second derivative of the loss of a stage in a blind direction**, at any matrix. -/
theorem inner_fderiv_gradient_blind (eps_pos : 0 < eps) {dual : question → unit → ℝ}
    (dual_eq : ∀ item, features item ⬝ᵥ dual item = 1 ∧
      ∀ other ≠ item, features other ⬝ᵥ dual item = 0) (item : question) {direction : channel → ℝ}
    (length : direction ⬝ᵥ direction = 1)
    (orthogonal : product features down item ⬝ᵥ direction = 0)
    (blind : ∀ answer, rows answer ⬝ᵥ direction = rows (target item) ⬝ᵥ direction) :
    inner ℝ (fderiv ℝ (gradient (stageLoss eps scale decay features base rows target)) down
        (singleChange (dual item) direction)) (singleChange (dual item) direction) =
      -(costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
          product features down item /
        (Fintype.card channel * rootSize eps (product features down item) ^ 3)) /
          Fintype.card question + decay * (dual item ⬝ᵥ dual item) := by
  set change := singleChange (dual item) direction with change_def
  set vector := product features down item with vector_def
  have smooth := contDiff_gradient (analyticOnNhd_stageLoss (unit := unit) features scale decay base
    rows target eps_pos).contDiff
  have moved (time : ℝ) : product features (down + time • change) item =
      vector + time • direction := by
    rw [product_add_smul, change_def, product_singleChange, (dual_eq item).1, one_smul]
  have line : HasDerivAt (fun time : ℝ => down + time • change) change 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const change).const_add down
  have start : down + (0 : ℝ) • change = down := by rw [zero_smul, add_zero]
  have curved : HasDerivAt (fun time : ℝ => inner ℝ
      (gradient (stageLoss eps scale decay features base rows target) (down + time • change))
        change) (inner ℝ (fderiv ℝ (gradient (stageLoss eps scale decay features base rows target))
          down change) change) 0 := by
    have outer := (start.symm ▸ (smooth.differentiable one_ne_zero down).hasFDerivAt :
      HasFDerivAt (gradient (stageLoss eps scale decay features base rows target))
        (fderiv ℝ (gradient (stageLoss eps scale decay features base rows target)) down)
        (down + (0 : ℝ) • change)).comp_hasDerivAt (0 : ℝ) line
    simpa using outer.inner ℝ (hasDerivAt_const (0 : ℝ) change)
  let factor : ℝ → ℝ := fun time =>
    -(costSlope scale rows (base item) (target item)
        (Landscape.Neural.rmsNorm eps (vector + time • direction)) ⬝ᵥ vector /
      (Fintype.card channel * rootSize eps (vector + time • direction) ^ 3))
  have formula (time : ℝ) : inner ℝ
      (gradient (stageLoss eps scale decay features base rows target) (down + time • change))
        change =
        time * factor time / Fintype.card question +
          decay * (inner ℝ down change + time * (dual item ⬝ᵥ dual item)) := by
    rw [change_def, inner_gradient_singleChange eps_pos dual_eq, ← change_def, moved,
      dotProduct_normalizedChange_line length orthogonal
        (costSlope_dotProduct_blind _ _ _ _ _ _ blind), inner_add_left, real_inner_smul_left,
      real_inner_self_eq_norm_sq, change_def, norm_singleChange, length, Real.sqrt_one, mul_one,
      Real.sq_sqrt (dotProduct_self_nonneg _), ← change_def]
    simp only [factor, written, ← product.eq_def features, moved]
  have positive : 0 < Fintype.card channel := by
    refine Fintype.card_pos_iff.2 (not_isEmpty_iff.1 fun empty => ?_)
    simp [dotProduct] at length
  have continuous : ContinuousAt factor 0 := by
    refine Continuous.continuousAt (Continuous.neg (Continuous.div ?_ ?_ fun time => ?_))
    · exact ((continuous_costSlope _ _ _ _).comp (continuous_rmsNorm_line eps_pos _ _)).dotProduct
        continuous_const
    · exact continuous_const.mul ((continuous_rootSize_line _ _).pow 3)
    · have := rootSize_pos (vector + time • direction) eps_pos
      positivity
  have explicit := ((hasDerivAt_mul_of_continuousAt continuous).div_const
    (Fintype.card question : ℝ)).fun_add ((((hasDerivAt_id (0 : ℝ)).mul_const
      (dual item ⬝ᵥ dual item)).const_add (inner ℝ down change)).const_mul decay)
  have same := curved.unique (explicit.congr_of_eventuallyEq (Eventually.of_forall formula))
  rw [same]
  simp [factor, written, vector_def, product]

/-- **At a critical point that is no strict saddle the slope hardly points along the write.** With
more channels than classes, the pairing of the slope with the write is at most a multiple of
`decay · root²`. -/
theorem costSlope_dotProduct_written_le (eps_pos : 0 < eps) {dual : question → unit → ℝ}
    (dual_eq : ∀ item, features item ⬝ᵥ dual item = 1 ∧
      ∀ other ≠ item, features other ⬝ᵥ dual item = 0)
    (room : Fintype.card category < Fintype.card channel)
    (rests : gradient (stageLoss eps scale decay features base rows target) down = 0)
    (regular : ¬IsStrictSaddle (stageLoss eps scale decay features base rows target) down)
    (item : question) :
    costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
        written eps features down item ≤
      Fintype.card question * Fintype.card channel * (dual item ⬝ᵥ dual item) *
        (decay * rootSize eps (product features down item) ^ 2) := by
  obtain ⟨direction, length, orthogonal, blind⟩ :=
    exists_blind rows (target item) room (product features down item)
  have curvature := inner_fderiv_gradient_blind (scale := scale) (decay := decay) (base := base)
    eps_pos dual_eq item length orthogonal blind
  have not_negative : 0 ≤ inner ℝ (fderiv ℝ (gradient (stageLoss eps scale decay features base rows
      target)) down (singleChange (dual item) direction)) (singleChange (dual item) direction) :=
    not_lt.1 fun negative => regular (isStrictSaddle_of_inner_neg (analyticOnNhd_stageLoss features
      scale decay base rows target eps_pos).contDiff rests negative)
  rw [curvature] at not_negative
  have questions : (0 : ℝ) < Fintype.card question := by
    exact_mod_cast Fintype.card_pos_iff.2 ⟨item⟩
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast (Nat.zero_le _).trans_lt room
  have root_pos := rootSize_pos (product features down item) eps_pos
  have write_eq : written eps features down item =
      (rootSize eps (product features down item))⁻¹ • product features down item :=
    rmsNorm_eq_smul _ _
  set slope := costSlope scale rows (base item) (target item) (written eps features down item)
  rw [write_eq, dotProduct_smul, smul_eq_mul]
  set root := rootSize eps (product features down item)
  set pairing := slope ⬝ᵥ product features down item
  have shape : root⁻¹ * pairing = Fintype.card question * Fintype.card channel * root ^ 2 *
      (pairing / (Fintype.card channel * root ^ 3) / Fintype.card question) := by
    field_simp
  have scaled : pairing / (Fintype.card channel * root ^ 3) / Fintype.card question ≤
      decay * (dual item ⬝ᵥ dual item) := by
    rw [neg_div] at not_negative
    linarith
  rw [shape]
  calc _ ≤ Fintype.card question * Fintype.card channel * root ^ 2 *
        (decay * (dual item ⬝ᵥ dual item)) := by gcongr
    _ = _ := by ring

/-! The witnesses: the matrix `0`, where every direction is orthogonal to the product, with
different class rows for the second derivative and equal ones for a critical point. -/

example := hasDerivAt_mul_of_continuousAt Real.continuous_exp.continuousAt

example (item : Fin 2) := inner_fderiv_gradient_blind (scale := 1) (decay := 0.01) (base := 0)
  (rows := ![![1, 0, 0], ![0, 1, 0]]) (target := id) (down := 0) (eps := 1e-5) (by norm_num)
  witness_dual item (direction := ![0, 0, 1]) (by simp [dotProduct, Fin.sum_univ_three])
  (by simp [product, Landscape.Neural.dense, dotProduct])
  fun answer => by fin_cases answer <;> fin_cases item <;> simp

/-- With class rows `0` the matrix `0` is the minimizer of the witnesses' loss, so no saddle. -/
theorem witness_regular : ¬IsStrictSaddle (stageLoss (unit := Fin 2) 1e-5 1 0.01
    (fun item input : Fin 2 => (if item = input then 1 else 0 : ℝ)) 0
    (0 : Fin 2 → Fin 3 → ℝ) id) 0 :=
  not_isStrictSaddle_of_isLocalMin
    (analyticOnNhd_stageLoss _ _ _ _ _ _ (by norm_num)).contDiff <|
      Eventually.of_forall fun other => by
        have equal (base write : Fin 3 → ℝ) :
            scoresAfter 1 (0 : Fin 2 → Fin 3 → ℝ) base write = 0 :=
          funext fun answer => by simp [scoresAfter]
        simp only [stageLoss, equal, norm_zero]
        linarith [sq_nonneg ‖other‖]

example (item : Fin 2) := costSlope_dotProduct_written_le (by norm_num) witness_dual (by simp)
  witness_rests witness_regular item

end Transformer.CapriMilli.Wide
