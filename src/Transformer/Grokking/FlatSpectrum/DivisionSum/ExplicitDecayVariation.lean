module

public import Transformer.Grokking.FlatSpectrum.ContractionDual
public import Transformer.Grokking.FlatSpectrum.Training.SquaredBounds

/-!
# The first-order inequality of a decayed minimum

Source: `review/flat_spectrum.md`, *Training reaches the optimal fit* (added), items WD2 and WD7,
used here for the task `a / b + c` of `experiments/capri_milli_v3/README.md`.

A decayed minimum `U Vᴴ = X` of the squared loss on the seen cells `Ω` of a table `K` minimizes
`½ ‖P_Ω (X − K)‖² + λ ‖X‖_S1` over all matrices (item WD2). Comparing `X` with the points of the
segment to a competitor `Y` and dividing by the length of the step gives

    ⟨P_Ω (X − K), X − Y⟩ + λ ‖X‖_S1 ≤ λ ‖Y‖_S1

(`pairing_add_nuclearNorm_le_of_isDecayedMin`). The comparison of the values alone
(`IsDecayedMin.fitLoss_add_le`) has half the first term. The explicit bounds on the weight decay
in `ExplicitDecay` are this inequality at a multiple `Y = t K` of the table.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Training

/-- A number whose multiples by every step in `(0, 1]` are at most `step² · curvature` is not
positive. -/
lemma nonpos_of_forall_step_mul_le {slope curvature : ℝ} (curvature_nonneg : 0 ≤ curvature)
    (bound : ∀ step : ℝ, 0 < step → step ≤ 1 → step * slope ≤ step ^ 2 * curvature) :
    slope ≤ 0 := by
  by_contra positive
  rw [not_le] at positive
  have half_pos : 0 < slope / (2 * (curvature + 1)) := by positivity
  set step := min 1 (slope / (2 * (curvature + 1))) with step_def
  have step_pos : 0 < step := lt_min one_pos half_pos
  have divided : slope ≤ step * curvature := by
    have := bound step step_pos (min_le_left _ _)
    exact le_of_mul_le_mul_left (by linarith [this]) step_pos
  have step_le : step * (2 * (curvature + 1)) ≤ slope :=
    (le_div_iff₀ (by positivity)).mp (min_le_right _ _)
  nlinarith

example : (0 : ℝ) ≤ 0 := nonpos_of_forall_step_mul_le (curvature := 1) zero_le_one
  fun step _ _ => by rw [mul_zero]; positivity

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq n]
  {Ω : Set (m × n)} {kernel : Matrix m n ℂ} {decay : ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- **The first-order inequality of a decayed minimum** (`review/flat_spectrum.md`, items WD2
and WD7): for the squared loss on `Ω` and a weight decay `λ ≥ 0`, the product `X = U Vᴴ` has
`⟨P_Ω (X − K), X − Y⟩ + λ ‖X‖_S1 ≤ λ ‖Y‖_S1` for every matrix `Y`. -/
theorem pairing_add_nuclearNorm_le_of_isDecayedMin (decay_nonneg : 0 ≤ decay)
    (minimal : IsDecayedMin (fitLoss Ω kernel) decay U V) (Y : Matrix m n ℂ) :
    pairing (mask Ω (U * Vᴴ - kernel)) (U * Vᴴ - Y) + decay * nuclearNorm (U * Vᴴ) ≤
      decay * nuclearNorm Y := by
  classical
  set X := U * Vᴴ
  have curvature_nonneg : 0 ≤ frobeniusSq (mask Ω (Y - X)) / 2 :=
    div_nonneg (frobeniusSq_nonneg _) zero_le_two
  have slope_nonpos := nonpos_of_forall_step_mul_le
    (slope := pairing (mask Ω (X - kernel)) (X - Y) + decay * nuclearNorm X -
      decay * nuclearNorm Y) curvature_nonneg fun step step_pos step_le => by
    have value := minimal.add_nuclearNorm_le decay_nonneg ((1 - step) • X + step • Y)
    have segment : (1 - step) • X + step • Y - X = step • (Y - X) := by
      rw [sub_smul, one_smul, smul_sub]
      abel
    have convex : nuclearNorm ((1 - step) • X + step • Y) ≤
        (1 - step) * nuclearNorm X + step * nuclearNorm Y := by
      refine (nuclearNorm_add_le _ _).trans_eq ?_
      rw [nuclearNorm_real_smul (sub_nonneg.mpr step_le), nuclearNorm_real_smul step_pos.le]
    have masked : mask Ω (step • (Y - X)) = step • mask Ω (Y - X) := by
      ext row column
      simp only [mask, of_apply, Matrix.smul_apply]
      split_ifs <;> simp
    rw [fitLoss_eq_add Ω kernel X (_ + _), segment, pairing_smul_right, masked,
      frobeniusSq_smul] at value
    have flipped : pairing (mask Ω (X - kernel)) (Y - X) =
        -pairing (mask Ω (X - kernel)) (X - Y) := by
      rw [pairing_sub_right, pairing_sub_right]
      ring
    rw [flipped] at value
    have scaled := mul_le_mul_of_nonneg_left convex decay_nonneg
    linarith
  linarith

/-- The `1 × 1` kernel `1` at the weight decay `¾`, whose decayed minimum is `¼`: against the
competitor `1` the inequality reads `9/16 + 3/16 ≤ 3/4`, an equality. -/
example := pairing_add_nuclearNorm_le_of_isDecayedMin (by norm_num)
  (isDecayedMin_one_sub (s := 1 / 2) (by norm_num) (by norm_num)) 1

end Transformer.Grokking.FlatSpectrum.DivisionSum
