import Transformer.CapriMilli.V1.RMSBackward

/-!
# Choosing the additive RMSNorm epsilon for 16-channel Capri Micro rows

The real-valued normalization used in the mask-675 experiment has two distinct
criteria: a uniform bound on the local gain and the fraction of the ideal
normalized row that is retained. Neither criterion specifies a training seed.
-/

namespace Transformer.Rotate90.CapriMicro.EpsilonStudy

open CapriMilli.V1 Landscape.Neural

/-- A positive target gain determines the least admissible regularization.
The necessity uses the actual derivative at the zero row. -/
theorem uniform_gain_iff {eps gain : ℝ} (heps : 0 < eps) (hg : 0 < gain) :
    (∀ x : EuclideanSpace ℝ (Fin 16), ‖fderiv ℝ (rmsVector eps) x‖ ≤ gain) ↔
      1 / gain ^ 2 ≤ eps := by
  have sharp : (∀ x : EuclideanSpace ℝ (Fin 16), ‖fderiv ℝ (rmsVector eps) x‖ ≤ gain) ↔
      1 / Real.sqrt eps ≤ gain := by
    constructor
    · intro h
      simpa only [rmsVector_fderiv_zero_norm heps] using h 0
    · exact fun h x => (rmsVector_fderiv_norm_le heps x).trans h
  rw [sharp, div_le_iff₀ (Real.sqrt_pos.mpr heps), div_le_iff₀ (sq_pos_of_pos hg)]
  rw [← sq_le_sq₀ (by norm_num : (0 : ℝ) ≤ 1) (by positivity : 0 ≤ gain * Real.sqrt eps),
    one_pow, mul_pow, Real.sq_sqrt heps.le, mul_comm]

/-- On a row of positive mean square, every coordinate retains the same
fraction of its epsilon-zero value. -/
theorem rms_retained {eps : ℝ} (v : Fin 16 → ℝ) (hs : 0 < meanSquare v) (i : Fin 16) :
    rmsNorm eps v i =
      (Real.sqrt (meanSquare v) / Real.sqrt (eps + meanSquare v)) * rmsNorm 0 v i := by
  simp only [rmsNorm, zero_add]
  field_simp [ne_of_gt (Real.sqrt_pos.mpr hs)]

/-- For a nonzero row, the retained fraction strictly decreases with epsilon. -/
theorem retained_strictly_decreases {s e₁ e₂ : ℝ} (hs : 0 < s) (h₁ : 0 ≤ e₁) (h₂ : e₁ < e₂) :
    Real.sqrt s / Real.sqrt (e₂ + s) < Real.sqrt s / Real.sqrt (e₁ + s) := by
  exact div_lt_div_of_pos_left (Real.sqrt_pos.mpr hs) (Real.sqrt_pos.mpr (by positivity))
    (Real.sqrt_lt_sqrt (by positivity) (by linarith))

/-- For a row of mean square s, retaining at least k times its ideal length
sets an upper bound on epsilon. Together with the uniform gain criterion
this gives both ends of the admissible interval. -/
theorem retention_iff {s eps k : ℝ} (hs : 0 < s) (he : 0 ≤ eps) (hk : 0 < k) :
    k ≤ Real.sqrt s / Real.sqrt (eps + s) ↔ eps ≤ s / k ^ 2 - s := by
  rw [le_div_iff₀ (Real.sqrt_pos.mpr (by positivity)),
    ← sq_le_sq₀ (by positivity : 0 ≤ k * Real.sqrt (eps + s)) (Real.sqrt_nonneg s),
    mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt hs.le,
    le_sub_iff_add_le, le_div_iff₀ (sq_pos_of_pos hk), mul_comm]

example : (99 / 100 : ℝ) ≤ Real.sqrt (1 / 10000) / Real.sqrt (1 / 1000000 + 1 / 10000) ∧
    ¬ ((99 / 100 : ℝ) ≤ Real.sqrt (1 / 10000) / Real.sqrt (1 / 100000 + 1 / 10000)) := by
  rw [retention_iff (by norm_num) (by norm_num) (by norm_num),
    retention_iff (by norm_num) (by norm_num) (by norm_num)]
  norm_num

/-- Opposite constant rows can be arbitrarily close. With zero epsilon the
gap in each normalized coordinate is always two, even away from zero. -/
theorem zero_epsilon_gap {t : ℝ} (ht : 0 < t) (i : Fin 16) :
    rmsNorm 0 (fun _ : Fin 16 => t) i - rmsNorm 0 (fun _ : Fin 16 => -t) i = 2 := by
  simp [rmsNorm, meanSquare, Real.sqrt_sq_eq_abs, abs_of_pos ht, ht.ne']
  ring

example : rmsNorm 0 (fun _ : Fin 16 => (1 / 1000000 : ℝ)) 0 -
    rmsNorm 0 (fun _ : Fin 16 => -(1 / 1000000 : ℝ)) 0 = 2 :=
  zero_epsilon_gap (by norm_num) _

example : (∀ x : EuclideanSpace ℝ (Fin 16), ‖fderiv ℝ (rmsVector (1 / 10000)) x‖ ≤ 100) := by
  apply (uniform_gain_iff (by norm_num) (by norm_num)).2
  norm_num

example : ¬ (∀ x : EuclideanSpace ℝ (Fin 16), ‖fderiv ℝ (rmsVector (1 / 100000)) x‖ ≤ 100) := by
  rw [uniform_gain_iff (by norm_num) (by norm_num)]
  norm_num

example : (∀ x : EuclideanSpace ℝ (Fin 16), ‖fderiv ℝ (rmsVector (1 / 1000000)) x‖ ≤ 1000) := by
  apply (uniform_gain_iff (by norm_num) (by norm_num)).2
  norm_num

example : rmsNorm (1 / 100000) (fun _ : Fin 16 => 1) 0 =
    (Real.sqrt (meanSquare (fun _ : Fin 16 => (1 : ℝ))) /
      Real.sqrt (1 / 100000 + meanSquare (fun _ : Fin 16 => (1 : ℝ)))) *
      rmsNorm 0 (fun _ : Fin 16 => 1) 0 := by
  apply rms_retained
  norm_num [meanSquare]

example : Real.sqrt 1 / Real.sqrt (1 / 10000 + 1) <
    Real.sqrt 1 / Real.sqrt (1 / 100000 + 1) :=
  retained_strictly_decreases (by norm_num) (by norm_num) (by norm_num)

#print axioms uniform_gain_iff
#print axioms rms_retained
#print axioms retained_strictly_decreases
#print axioms retention_iff
#print axioms zero_epsilon_gap

end Transformer.Rotate90.CapriMicro.EpsilonStudy
