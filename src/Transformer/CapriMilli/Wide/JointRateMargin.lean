module

public import Transformer.CapriMilli.Wide.JointRateQuestion
public import Transformer.CapriMilli.Wide.JointSlope
public import Transformer.CapriMilli.V3.ExistsTrained

/-!
# A much wider Capri-Milli at one learning rate: a loss of middle size has a slope

A question whose write nearly rests has a very small or a very large loss
(`EvenRows.loss_small_or_large`): at most `(K - 1) exp (-margin)` for `K` classes or at least
`margin`, with `margin = restMargin scale size C` for `C` channels. The first case is a right
answer. The second is where gradient descent could stop at a wrong answer; `JointRateRun.lean`
excludes it by the size of the loss, which never exceeds that of the start.

The margin grows with the channels: for rows of the squared length `level · C` it is `C` times
`scale √level / 10 - 6 level`, which is positive for a small level.
-/

@[expose] public section

open Transformer.Grokking.Geometry (probability sum_probability)
open Transformer.Landscape.Neural (crossEntropy rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category] [Nonempty channel]
  {size scale eps : ℝ} {rows : category → channel → ℝ} {base vector : channel → ℝ}
  {target : category}

/-- How far ahead or behind the right class is where a question nearly rests. The stream before the
write may cost `6 size`. -/
noncomputable def restMargin (scale size channels : ℝ) : ℝ :=
  scale * (√size * √channels / 10) - 6 * size

/-- **A question that nearly rests has a very small or a very large loss.** -/
theorem EvenRows.loss_small_or_large [Nontrivial category] (even : EvenRows size rows)
    (size_pos : 0 < size) (eps_pos : 0 < eps) (scale_pos : 0 < scale)
    (lead : ∀ row, |base ⬝ᵥ rows row| ≤ 3 * size) {error : ℝ}
    (wrong_pos : 0 < wrongPart scale rows base target (rmsNorm eps vector))
    (error_le : rootSize eps vector * error ≤
      scale * wrongPart scale rows base target (rmsNorm eps vector) * √size / 10)
    (small : ∀ direction : channel → ℝ, |costSlope scale rows base target (rmsNorm eps vector) ⬝ᵥ
      normalizedChange eps vector direction| ≤ error * √(direction ⬝ᵥ direction)) :
    crossEntropy (scoresAfter scale rows base (rmsNorm eps vector)) target ≤
        (Fintype.card category - 1) *
          Real.exp (-restMargin scale size (Fintype.card channel)) ∨
      restMargin scale size (Fintype.card channel) ≤
        crossEntropy (scoresAfter scale rows base (rmsNorm eps vector)) target := by
  have apart (other : category) : scoresAfter scale rows base (rmsNorm eps vector) target -
      scoresAfter scale rows base (rmsNorm eps vector) other =
        (base ⬝ᵥ rows target - base ⬝ᵥ rows other) +
          scale * (rmsNorm eps vector ⬝ᵥ (rows target - rows other)) := by
    rw [scoresAfter_eq, scoresAfter_eq, dotProduct_sub, dotProduct_comm (rows target),
      dotProduct_comm (rows other)]
    ring
  have own := abs_le.1 (lead target)
  rcases even.ahead_or_behind size_pos eps_pos scale_pos wrong_pos error_le small with
    ahead | behind
  · refine .inl (V3.crossEntropy_le_of_margin fun other different => ?_)
    have margin := mul_le_mul_of_nonneg_left (ahead other different) scale_pos.le
    have rival := abs_le.1 (lead other)
    have := apart other
    rw [restMargin]
    linarith
  · obtain ⟨other, different⟩ := exists_ne target
    refine .inr ?_
    have margin := mul_le_mul_of_nonneg_left (behind other different) scale_pos.le
    have rival := abs_le.1 (lead other)
    have := apart other
    have top : scoresAfter scale rows base (rmsNorm eps vector) other ≤
        Real.log (∑ answer, Real.exp (scoresAfter scale rows base (rmsNorm eps vector) answer)) :=
      (Real.le_log_iff_exp_le (Landscape.Neural.sum_exp_pos _ target)).2
        (Finset.single_le_sum (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ other))
    rw [restMargin, crossEntropy]
    linarith

/-! The witness: two unit rows of two channels and the vector `(10, -10)` for `eps = 1`, whose write
nearly points along the slope. -/

private theorem witness_small (direction : Fin 2 → ℝ) :
    |costSlope 1 (fun row index : Fin 2 => if row = index then (1 : ℝ) else 0) 0 0
      (rmsNorm 1 ![10, -10]) ⬝ᵥ normalizedChange 1 ![10, -10] direction| ≤
    wrongPart 1 (fun row index : Fin 2 => if row = index then (1 : ℝ) else 0) 0 0
      (rmsNorm 1 ![10, -10]) / (10 * rootSize 1 ![(10 : ℝ), -10]) * √(direction ⬝ᵥ direction) := by
  have total := sum_probability (scoresAfter 1 (fun row index : Fin 2 =>
    if row = index then (1 : ℝ) else 0) 0 (rmsNorm 1 ![10, -10])) 0
  have root_pos := rootSize_pos ![(10 : ℝ), -10] one_pos
  have square := sq_rootSize ![(10 : ℝ), -10] one_pos
  set root := rootSize 1 ![(10 : ℝ), -10] with root_eq
  have square_eq : root ^ 2 = 101 := by
    rw [square]
    norm_num [Landscape.Neural.meanSquare, Fin.sum_univ_two]
  rw [Fin.sum_univ_two] at total
  have wrong_eq : wrongPart 1 (fun row index : Fin 2 => if row = index then (1 : ℝ) else 0) 0 0
      (rmsNorm 1 ![10, -10]) = probability (scoresAfter 1 (fun row index : Fin 2 =>
        if row = index then (1 : ℝ) else 0) 0 (rmsNorm 1 ![10, -10])) 1 := by
    rw [wrongPart]
    linarith
  have wrong_pos : 0 < probability (scoresAfter 1 (fun row index : Fin 2 =>
      if row = index then (1 : ℝ) else 0) 0 (rmsNorm 1 ![10, -10])) 1 :=
    Transformer.Grokking.Geometry.probability_pos _ _
  rw [costSlope_dotProduct_eq, wrong_eq, Fin.sum_univ_two]
  set wrong := probability (scoresAfter 1 (fun row index : Fin 2 =>
    if row = index then (1 : ℝ) else 0) 0 (rmsNorm 1 ![10, -10])) 1
  have moved : ((fun index : Fin 2 => if 0 = index then (1 : ℝ) else 0) -
      fun index : Fin 2 => if 1 = index then (1 : ℝ) else 0) ⬝ᵥ
        normalizedChange 1 ![10, -10] direction = (direction 0 - direction 1) / (101 * root) := by
    rw [← square_eq]
    simp only [normalizedChange, dotProduct, Fin.sum_univ_two, Pi.sub_apply, Pi.smul_apply,
      smul_eq_mul, ← root_eq, Fintype.card_fin, Matrix.cons_val_zero, Matrix.cons_val_one]
    norm_num
    field_simp
    rw [show root ^ 2 = 101 from square_eq]
    ring
  rw [moved, sub_self, zero_dotProduct, mul_zero, zero_add, one_mul, abs_neg, abs_mul,
    abs_of_pos wrong_pos, abs_div, abs_of_pos (by positivity : 0 < 101 * root), div_mul_eq_mul_div,
    mul_div_assoc]
  refine mul_le_mul_of_nonneg_left ?_ wrong_pos.le
  have length : |direction 0 - direction 1| ≤ 2 * √(direction ⬝ᵥ direction) := by
    rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2), ← Real.sqrt_mul (by norm_num)]
    refine Real.abs_le_sqrt ?_
    simp only [dotProduct, Fin.sum_univ_two]
    nlinarith [sq_nonneg (direction 0 + direction 1), sq_nonneg (direction 0),
      sq_nonneg (direction 1)]
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_nonneg root_pos.le (Real.sqrt_nonneg (direction ⬝ᵥ direction)),
    mul_le_mul_of_nonneg_left length root_pos.le]

private theorem witness_error_le : rootSize 1 ![(10 : ℝ), -10] *
    (wrongPart 1 (fun row index : Fin 2 => if row = index then (1 : ℝ) else 0) 0 0
      (rmsNorm 1 ![10, -10]) / (10 * rootSize 1 ![(10 : ℝ), -10])) ≤
    1 * wrongPart 1 (fun row index : Fin 2 => if row = index then (1 : ℝ) else 0) 0 0
      (rmsNorm 1 ![10, -10]) * √1 / 10 := by
  have := rootSize_pos ![(10 : ℝ), -10] one_pos
  rw [Real.sqrt_one, mul_one, one_mul]
  refine le_of_eq ?_
  field_simp

example := evenRows_unit.ahead_or_behind (target := 0) (base := 0) (vector := ![10, -10])
  one_pos one_pos one_pos (wrongPart_pos _ _ _ _) witness_error_le witness_small

example := evenRows_unit.loss_small_or_large (target := 0) (base := 0) (vector := ![10, -10])
  one_pos one_pos one_pos (by simp) (wrongPart_pos _ _ _ _) witness_error_le witness_small

end Transformer.CapriMilli.Wide
