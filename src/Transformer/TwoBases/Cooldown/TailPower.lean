module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Transformer.TwoBases.Cooldown.Tail

/-!
# How far a smaller spread can lower a chance

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The number of wrong answers*.

* `tail_rpow_le`: when the spread falls by the factor `scale`, so that a height becomes `scale` times
  itself, the chance to pass it, doubled, falls at most to its power `scale ^ 2`.

This is a statement about `log (2 * tail height) / height ^ 2`, which rises with the height by Mills'
bound.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Real

/-- **The power that a smaller spread can give at most.** -/
theorem tail_rpow_le {height scale : ℝ} (height_nonneg : 0 ≤ height) (scale_ge : 1 ≤ scale) :
    (2 * tail height) ^ (scale ^ 2) ≤ 2 * tail (scale * height) := by
  rcases height_nonneg.eq_or_lt with rfl | height_pos
  · rw [mul_zero, tail_zero]
    norm_num
  -- What decides the sign of the slope is `0` at `0` and rises, by Mills' bound.
  set rest : ℝ → ℝ := fun place =>
    -2 * log (2 * tail place) - place * (density place / tail place) with rest_def
  have rest_slope : ∀ place, HasDerivAt rest
      (density place / tail place * (1 + place ^ 2 - place * (density place / tail place))) place :=
    fun place => by
      have positive := tail_pos place
      have logarithm := ((hasDerivAt_tail place).const_mul 2).log (by positivity)
      have ratio := (hasDerivAt_density place).div (hasDerivAt_tail place) positive.ne'
      refine HasDerivAt.congr_deriv (f := rest)
        ((logarithm.const_mul (-2)).sub ((hasDerivAt_id place).mul ratio)) ?_
      simp only [id]
      field_simp
      ring
  have rest_mono : Monotone rest := monotone_of_deriv_nonneg
    (fun place => (rest_slope place).differentiableAt) fun place => by
      rw [(rest_slope place).deriv]
      have positive := tail_pos place
      have mills := mul_density_le_tail place
      rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)] at mills
      refine mul_nonneg (div_nonneg (density_pos place).le positive.le) ?_
      rw [sub_nonneg, ← mul_div_assoc, div_le_iff₀ positive]
      linarith
  have rest_zero : rest 0 = 0 := by simp [rest_def, tail_zero]
  have ratio_slope : ∀ place, 0 < place → HasDerivAt
      (fun inner => log (2 * tail inner) / inner ^ 2) (rest place / place ^ 3) place :=
    fun place place_pos => by
      have positive := tail_pos place
      have logarithm := ((hasDerivAt_tail place).const_mul 2).log (by positivity)
      convert logarithm.div (hasDerivAt_pow 2 place) (by positivity) using 1
      simp only [rest_def]
      field_simp
      ring
  have ratio_mono : MonotoneOn (fun inner => log (2 * tail inner) / inner ^ 2) (Set.Ioi 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ioi 0)
      (fun place member => (ratio_slope place member).continuousAt.continuousWithinAt)
      (fun place member => (ratio_slope place (by simpa using member)).differentiableAt.differentiableWithinAt)
      fun place member => by
        have place_pos : 0 < place := by simpa using member
        rw [(ratio_slope place place_pos).deriv]
        have := rest_zero.symm.trans_le (rest_mono place_pos.le)
        positivity
  have further : height ≤ scale * height := le_mul_of_one_le_left height_pos.le scale_ge
  have compared := ratio_mono (Set.mem_Ioi.2 height_pos)
    (Set.mem_Ioi.2 (height_pos.trans_le further)) further
  have scale_pos : 0 < scale := by linarith
  dsimp only at compared
  rw [div_le_div_iff₀ (by positivity) (by positivity)] at compared
  have positive := tail_pos height
  have positive' := tail_pos (scale * height)
  rw [← log_le_log_iff (by positivity) (by positivity), log_rpow (by positivity)]
  have square : 0 < height ^ 2 := by positivity
  nlinarith

end Transformer.TwoBases.Cooldown
