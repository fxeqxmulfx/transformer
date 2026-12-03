module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseCompetition
public import Transformer.Rotate90.CapriMicro.NormBounds

/-!
# Weighted exponential bounds on a residual ball

Source: `review/flat_spectrum.md`, *Testing signed recovery from the tied
rows*. Exponential weights at the center define a mean contrast vector.
Jensen bounds the weighted exponential sum from below using one dot
product with that vector. The Euclidean radius bounds the dot product.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset CapriNorm

variable {Q I : Type*} [Fintype I]

/-- The center mass multiplied by the smallest possible exponential of
the mean contrast against a residual of length at most `radius`. -/
noncomputable def residualExponentialLower (s : Finset Q) (weight center : Q → ℝ)
    (direction : Q → I → ℝ) (radius : ℝ) : ℝ :=
  let tilted q := weight q * Real.exp (center q)
  let mass := ∑ q ∈ s, tilted q
  let mean i := (∑ q ∈ s, tilted q * direction q i) / mass
  mass * Real.exp (-(radius * l2 mean))

/-- A termwise upper bound on the same residual ball. -/
noncomputable def residualExponentialUpper (s : Finset Q) (weight center : Q → ℝ)
    (direction : Q → I → ℝ) (radius : ℝ) : ℝ :=
  ∑ q ∈ s, weight q * Real.exp (center q + radius * l2 (direction q))

theorem residualExponentialLower_nonneg (s : Finset Q) (weight center : Q → ℝ)
    (direction : Q → I → ℝ) (radius : ℝ) (hw : ∀ q ∈ s, 0 ≤ weight q) :
    0 ≤ residualExponentialLower s weight center direction radius :=
  mul_nonneg (sum_nonneg fun q hq => mul_nonneg (hw q hq) (Real.exp_pos _).le) (Real.exp_pos _).le

/-- Jensen's inequality uses the weights at the operand sum. Cancellation
between contrast vectors decreases the bound on how much a residual can
lower the exponential sum. -/
theorem residualExponentialLower_le (s : Finset Q) (weight center : Q → ℝ)
    (direction : Q → I → ℝ) (residual : I → ℝ) {radius : ℝ}
    (hR : l2 residual ≤ radius) (hw : ∀ q ∈ s, 0 ≤ weight q) :
    residualExponentialLower s weight center direction radius ≤
      ∑ q ∈ s, weight q * Real.exp (center q + ∑ i, residual i * direction q i) := by
  let tilted q := weight q * Real.exp (center q)
  let mass := ∑ q ∈ s, tilted q
  let mean (i : I) := (∑ q ∈ s, tilted q * direction q i) / mass
  let x q := ∑ i, residual i * direction q i
  have hβ (q : Q) (hq : q ∈ s) : 0 ≤ tilted q := mul_nonneg (hw q hq) (Real.exp_pos _).le
  have hM : 0 ≤ mass := sum_nonneg hβ
  change mass * Real.exp (-(radius * l2 mean)) ≤ ∑ q ∈ s, weight q * Real.exp (center q + x q)
  rcases hM.eq_or_lt with hz | hp
  · rw [← hz, zero_mul]
    exact sum_nonneg fun q hq => mul_nonneg (hw q hq) (Real.exp_pos _).le
  have hm : (∑ q ∈ s, tilted q * x q) / mass = ∑ i, residual i * mean i := by
    simp only [x, mul_sum]
    rw [sum_comm, sum_div]
    apply sum_congr rfl
    intro i _
    unfold mean
    rw [← mul_div_assoc, mul_sum]
    congr 1
    exact sum_congr rfl fun q _ => by ring
  have hj := exp_normalized_weighted_mean_le s tilted x hp hβ rfl
  have hdot := (abs_dot_le residual mean).trans (mul_le_mul_of_nonneg_right hR (l2_nonneg mean))
  have hlow : -(radius * l2 mean) ≤ (∑ q ∈ s, tilted q * x q) / mass := by
    rw [hm]
    exact (neg_le_neg hdot).trans (neg_abs_le _)
  calc
    _ ≤ mass * Real.exp ((∑ q ∈ s, tilted q * x q) / mass) :=
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hlow) hM
    _ ≤ mass * ((∑ q ∈ s, tilted q * Real.exp (x q)) / mass) :=
      mul_le_mul_of_nonneg_left hj hM
    _ = ∑ q ∈ s, tilted q * Real.exp (x q) := by
      field_simp [hp.ne']
    _ = _ := sum_congr rfl fun q _ => by rw [Real.exp_add]; exact mul_assoc _ _ _

/-- Bound each wrong-score term by its largest value on the Euclidean ball. -/
theorem le_residualExponentialUpper (s : Finset Q) (weight center : Q → ℝ)
    (direction : Q → I → ℝ) (residual : I → ℝ) {radius : ℝ}
    (hR : l2 residual ≤ radius) (hw : ∀ q ∈ s, 0 ≤ weight q) :
    (∑ q ∈ s, weight q * Real.exp (center q + ∑ i, residual i * direction q i)) ≤
      residualExponentialUpper s weight center direction radius := by
  apply sum_le_sum
  intro q hq
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (hw q hq)
  refine add_le_add le_rfl ((le_abs_self _).trans ((abs_dot_le _ _).trans ?_))
  exact mul_le_mul_of_nonneg_right hR (l2_nonneg _)

example :
    residualExponentialLower (univ : Finset Bool) (fun _ => 1) (fun _ => 0)
      (fun (_ : Bool) (_ : Fin 1) => 0) 0 ≤ 2 := by
  norm_num [residualExponentialLower, nsmul_eq_mul]

end Transformer.Rotate90.CapriMicro
