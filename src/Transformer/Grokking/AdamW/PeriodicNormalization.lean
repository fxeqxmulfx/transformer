module

public import Transformer.Grokking.AdamW.PeriodicTracking

/-!
# Normalizing moments that track a periodic reference

Source: `review/flat_spectrum.md`, *Tracking the periodic AdamW direction at moving weights*.
The positive optimizer epsilon controls the effect of errors in both
moment buffers, even at a zero reference variance.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter
open scoped Topology

/-- A square-root difference is controlled by the root of the absolute difference. -/
theorem abs_sqrt_sub_le_sqrt_abs {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    |Real.sqrt a - Real.sqrt b| ≤ Real.sqrt |a - b| := by
  wlog h : b ≤ a generalizing a b
  · rw [abs_sub_comm (Real.sqrt a), abs_sub_comm a]
    exact this hb ha (le_of_not_ge h)
  have hd := sub_nonneg.mpr (Real.sqrt_le_sqrt h)
  rw [abs_of_nonneg hd, abs_of_nonneg (sub_nonneg.mpr h)]
  apply Real.le_sqrt_of_sq_le
  have he := mul_nonneg (Real.sqrt_nonneg b) hd
  nlinarith only [he, Real.sq_sqrt ha, Real.sq_sqrt hb]

/-- Perturbing the normalized direction costs a first-moment error
divided by epsilon and a square-root variance error with a second
epsilon factor. -/
theorem abs_normalized_direction_sub_le {m m' v v' epsilon bound : ℝ}
    (he : 0 < epsilon) (hv : 0 ≤ v) (hv' : 0 ≤ v') (hm' : |m'| ≤ bound) :
    |m / (Real.sqrt v + epsilon) - m' / (Real.sqrt v' + epsilon)| ≤
      |m - m'| / epsilon + bound * Real.sqrt |v - v'| / epsilon ^ 2 := by
  let D := Real.sqrt v + epsilon
  let D' := Real.sqrt v' + epsilon
  have hD : epsilon ≤ D := by dsimp only [D]; linarith [Real.sqrt_nonneg v]
  have hD' : epsilon ≤ D' := by dsimp only [D']; linarith [Real.sqrt_nonneg v']
  have hpos := he.trans_le hD
  have hpos' := he.trans_le hD'
  have hfloor : epsilon ^ 2 ≤ D * D' := by
    simpa only [pow_two] using mul_le_mul hD hD' he.le hpos.le
  have hEq : m / D - m' / D' = (m - m') / D + m' * (D' - D) / (D * D') := by
    field_simp
    ring
  have hN : |m' * (D' - D)| ≤ bound * Real.sqrt |v - v'| := by
    rw [abs_mul]
    apply mul_le_mul hm' _ (abs_nonneg _) ((abs_nonneg _).trans hm')
    change |Real.sqrt v' + epsilon - (Real.sqrt v + epsilon)| ≤ Real.sqrt |v - v'|
    rw [add_sub_add_right_eq_sub, abs_sub_comm (Real.sqrt v')]
    exact abs_sqrt_sub_le_sqrt_abs hv hv'
  change |m / D - m' / D'| ≤ _
  rw [hEq]
  refine (abs_add_le _ _).trans ?_
  rw [abs_div, abs_div, abs_of_pos hpos, abs_of_pos (mul_pos hpos hpos')]
  exact add_le_add (div_le_div_of_nonneg_left (abs_nonneg _) he hD)
    ((div_le_div_of_nonneg_left (abs_nonneg _) (sq_pos_of_pos he) hfloor).trans
      (div_le_div_of_nonneg_right hN (sq_nonneg epsilon)))

/-- A bound on the actual normalized direction controls the variance
error with one factor of optimizer epsilon in the denominator. -/
theorem abs_normalized_direction_sub_le_of_direction_bound {m m' v v' epsilon bound : ℝ}
    (he : 0 < epsilon) (hv : 0 ≤ v) (hv' : 0 ≤ v')
    (hbound : |m / (Real.sqrt v + epsilon)| ≤ bound) :
    |m / (Real.sqrt v + epsilon) - m' / (Real.sqrt v' + epsilon)| ≤
      (|m - m'| + bound * Real.sqrt |v - v'|) / epsilon := by
  let D := Real.sqrt v + epsilon
  let D' := Real.sqrt v' + epsilon
  have hD : 0 < D := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he
  have hD' : epsilon ≤ D' := le_add_of_nonneg_left (Real.sqrt_nonneg _)
  have heq : m / D - m' / D' = ((m - m') + (m / D) * (D' - D)) / D' := by
    field_simp [hD.ne', (he.trans_le hD').ne']
    ring
  change |m / D - m' / D'| ≤ _
  rw [heq, abs_div, abs_of_pos (he.trans_le hD')]
  apply (div_le_div_of_nonneg_left (abs_nonneg _) he hD').trans
  apply div_le_div_of_nonneg_right _ he.le
  refine (abs_add_le _ _).trans (add_le_add le_rfl ?_)
  rw [abs_mul]
  apply mul_le_mul hbound _ (abs_nonneg _) ((abs_nonneg _).trans hbound)
  change |Real.sqrt v' + epsilon - (Real.sqrt v + epsilon)| ≤ _
  rw [add_sub_add_right_eq_sub, abs_sub_comm (Real.sqrt v')]
  exact abs_sqrt_sub_le_sqrt_abs hv hv'

/-- A growing retained clock keeps a tracking estimate valid after
bias correction whenever the reference stream is bounded. -/
theorem bias_corrected_tracking {beta C : ℝ} {clock : ℕ → ℕ} {raw ref : ℕ → ℝ}
    (hb : 0 ≤ beta) (hβ : beta < 1) (hclock : Tendsto clock atTop atTop)
    (href : ∀ᶠ t in atTop, |ref t| ≤ C)
    (herr : Tendsto (fun t => raw t - ref t) atTop (𝓝 0)) :
    Tendsto (fun t => raw t / (1 - beta ^ clock t) - ref t) atTop (𝓝 0) := by
  have hp : Tendsto (fun t => beta ^ clock t) atTop (𝓝 0) :=
    (tendsto_pow_atTop_nhds_zero_of_lt_one hb hβ).comp hclock
  have hden : Tendsto (fun t => 1 - beta ^ clock t) atTop (𝓝 1) := by
    simpa only [sub_zero] using (tendsto_const_nhds (x := (1 : ℝ))).sub hp
  have hpow : Tendsto (fun t => ref t * beta ^ clock t) atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    refine squeeze_zero' (g := fun t => C * beta ^ clock t) (Eventually.of_forall fun _ => norm_nonneg _) ?_ ?_
    · filter_upwards [href] with t ht
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg hb _)]
      exact mul_le_mul_of_nonneg_right ht (pow_nonneg hb _)
    · simpa only [mul_zero] using hp.const_mul C
  have ht : Tendsto (fun t => ((raw t - ref t) + ref t * beta ^ clock t) / (1 - beta ^ clock t))
      atTop (𝓝 0) := by
    simpa only [Pi.div_def, zero_add, zero_div] using (herr.add hpow).div hden (by norm_num)
  apply ht.congr'
  filter_upwards [hclock.eventually_gt_atTop 0] with t ht'
  have hne : 1 - beta ^ clock t ≠ 0 := (sub_pos.mpr (pow_lt_one₀ hb hβ ht'.ne')).ne'
  field_simp
  ring

/-- Small errors in the two corrected buffers give a small error in
the adaptive direction. The variance inputs may approach zero. -/
theorem normalized_direction_tracking {m m' v v' : ℕ → ℝ} {epsilon bound : ℝ}
    (he : 0 < epsilon)
    (hv : ∀ᶠ t in atTop, 0 ≤ v t) (hv' : ∀ᶠ t in atTop, 0 ≤ v' t) (hm' : ∀ᶠ t in atTop, |m' t| ≤ bound)
    (hm : Tendsto (fun t => m t - m' t) atTop (𝓝 0))
    (hvar : Tendsto (fun t => v t - v' t) atTop (𝓝 0)) :
    Tendsto (fun t => m t / (Real.sqrt (v t) + epsilon) - m' t / (Real.sqrt (v' t) + epsilon))
      atTop (𝓝 0) := by
  apply tendsto_zero_iff_norm_tendsto_zero.mpr
  refine squeeze_zero' (g := fun t => |m t - m' t| / epsilon + bound * Real.sqrt |v t - v' t| / epsilon ^ 2)
    (Eventually.of_forall fun _ => norm_nonneg _) ?_ ?_
  · filter_upwards [hv, hv', hm'] with t ht ht' hmt
    rw [Real.norm_eq_abs]
    exact abs_normalized_direction_sub_le he ht ht' hmt
  · simpa only [abs_zero, Real.sqrt_zero, mul_zero, zero_div, add_zero] using
      (hm.abs.div_const epsilon).add ((hvar.abs.sqrt.const_mul bound).div_const (epsilon ^ 2))

example :
    |(1 : ℝ) / (Real.sqrt 0 + 1) - (2 : ℝ) / (Real.sqrt 1 + 1)| ≤
      |(1 : ℝ) - 2| / 1 + 2 * Real.sqrt |(0 : ℝ) - 1| / 1 ^ 2 :=
  abs_normalized_direction_sub_le zero_lt_one le_rfl zero_le_one (by norm_num)

example :
    |(1 : ℝ) / (Real.sqrt 0 + 1) - (2 : ℝ) / (Real.sqrt 1 + 1)| ≤
      (|(1 : ℝ) - 2| + 1 * Real.sqrt |(0 : ℝ) - 1|) / 1 :=
  abs_normalized_direction_sub_le_of_direction_bound zero_lt_one le_rfl zero_le_one (by norm_num)

end Transformer.Grokking.AdamW
