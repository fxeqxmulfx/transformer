module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Tactic

/-!
# One step of a descent whose direction has an error

Source: `review/flat_spectrum.md`, items WD13 and WD17, for the update of AdamW
(`Transformer.Grokking.Protocol.AdamConvergence.Descent`). In a real Hilbert space let the step be
`-rate · (u + δ)`, where the direction `u` belongs to the gradient `s`: `ε ‖u‖² ≤ ⟪s, u⟫` and
`‖s‖ ≤ C ‖u‖`. The error `δ` costs at most `‖s‖ ‖δ‖ ≤ C ‖u‖ ‖δ‖`, which is at most
`ε ‖u‖² / 2 + C² ‖δ‖² / (2 ε)`. With `‖u + δ‖² ≤ 2 ‖u‖² + 2 ‖δ‖²` and `L · rate ≤ ε / 8` for the
constant `L` of the descent lemma, the step lowers the function by `ε / (8 rate)` times its squared
length, up to `rate (ε / 2 + C² / (2 ε)) ‖δ‖²` (`perturbed_step_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

/-- **Descent of one perturbed step.** The step is `-rate · (u + δ)`, the gradient `s` satisfies
`ε ‖u‖² ≤ ⟪s, u⟫` and `‖s‖ ≤ C ‖u‖`, and `L · rate ≤ ε / 8` for the constant `L` of the descent
lemma. -/
theorem perturbed_step_le {space : Type*} [NormedAddCommGroup space] [InnerProductSpace ℝ space]
    {slope direction error step : space} {eps before after rate smoothness factor size : ℝ}
    (eps_pos : 0 < eps) (rate_pos : 0 < rate) (small : smoothness * rate ≤ eps / 8)
    (step_eq : step = -(rate • (direction + error)))
    (aligned : eps * ‖direction‖ ^ 2 ≤ inner ℝ slope direction)
    (slope_le : ‖slope‖ ≤ factor * ‖direction‖) (error_le : ‖error‖ ≤ size)
    (quadratic : after ≤ before + inner ℝ slope step + smoothness * ‖step‖ ^ 2) :
    after ≤ before - eps / 8 / rate * ‖step‖ ^ 2 +
      rate * ((eps / 2 + factor ^ 2 / (2 * eps)) * size ^ 2) := by
  have length : ‖step‖ = rate * ‖direction + error‖ := by
    rw [step_eq, norm_neg, norm_smul, Real.norm_of_nonneg rate_pos.le]
  have cross : -(‖slope‖ * ‖error‖) ≤ inner ℝ slope error :=
    (abs_le.1 (abs_real_inner_le_norm slope error)).1
  have cross_le : ‖slope‖ * ‖error‖ ≤ eps / 2 * ‖direction‖ ^ 2 +
      factor ^ 2 / (2 * eps) * ‖error‖ ^ 2 := by
    refine (mul_le_mul_of_nonneg_right slope_le (norm_nonneg _)).trans ?_
    rw [← sub_nonneg]
    have square : eps / 2 * ‖direction‖ ^ 2 + factor ^ 2 / (2 * eps) * ‖error‖ ^ 2 -
        factor * ‖direction‖ * ‖error‖ =
        (eps * ‖direction‖ - factor * ‖error‖) ^ 2 / (2 * eps) := by
      field_simp
      ring
    rw [square]
    positivity
  have spread : ‖direction + error‖ ^ 2 ≤ 2 * ‖direction‖ ^ 2 + 2 * ‖error‖ ^ 2 := by
    nlinarith [norm_add_le direction error, norm_nonneg (direction + error),
      sq_nonneg (‖direction‖ - ‖error‖)]
  have error_sq : ‖error‖ ^ 2 ≤ size ^ 2 := pow_le_pow_left₀ (norm_nonneg _) error_le 2
  have weighted := mul_le_mul_of_nonneg_left error_sq
    (by positivity : 0 ≤ eps / 2 + factor ^ 2 / (2 * eps))
  have absorbed := mul_le_mul_of_nonneg_right small (sq_nonneg ‖direction + error‖)
  have inner_step : inner ℝ slope step =
      -(rate * (inner ℝ slope direction + inner ℝ slope error)) := by
    rw [step_eq, inner_neg_right, real_inner_smul_right, inner_add_right]
  have gain : eps / 8 / rate * ‖step‖ ^ 2 = rate * (eps / 8 * ‖direction + error‖ ^ 2) := by
    rw [length]
    field_simp
  rw [gain]
  rw [inner_step, length] at quadratic
  have total : -(inner ℝ slope direction + inner ℝ slope error) +
      smoothness * rate * ‖direction + error‖ ^ 2 ≤ -(eps / 8 * ‖direction + error‖ ^ 2) +
        (eps / 2 + factor ^ 2 / (2 * eps)) * size ^ 2 := by
    nlinarith
  have scaled := mul_le_mul_of_nonneg_left total rate_pos.le
  nlinarith

/-! The witness: the function `x² / 2` on the line at `1`, with the slope and the direction `1`,
the error `1` and the rate `1/8`. The step is `-1/4`. -/

example := perturbed_step_le (eps := 1) (slope := (1 : ℝ)) (direction := 1) (error := 1)
  (step := -(1 / 4)) (before := 1 / 2) (after := 9 / 32) (rate := 1 / 8) (smoothness := 1)
  (factor := 1) (size := 1) one_pos (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
