module

public import Transformer.TwoBases.SelfFound.SpeedSlight

/-!
# When a unit has won three quarters

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed.

`missing_le_of_fall`: a unit with which the error on the data is `2 / 5` of `featureMass * mass`
below the error without it has at most a quarter missing. On exact data no unit can lower the error
by more than half of this product. The error is the one of the actual training, with features and a
residual that are only near the exact ones, so the condition can be read off from a run. The error
without the unit is half the squared size of the residual that the units before it left. It is not
the error at the start of the unit, which may be higher.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {featureMass mass gap error total : ℝ}

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {residual : D → B → A → ℂ} {unit : ProductUnit A B A}

variable (parts : IsParts part) (waves : IsOrthogonal wave mass)
  (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
  (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
  (near : IsNear features other (formData features wave part) residual gap error)
  (slight : IsSlight gap error (reachOf total 5))

include parts waves orthogonal numbers total_nonneg near slight

/-- **A unit with which the error is `2 / 5` of `featureMass * mass` below the error without it has
at most a quarter missing.** On exact data no unit can lower the error by more than half of this
product. -/
lemma missing_le_of_fall (fall : dataError other residual unit ≤
    1 / 2 * ‖tensorOf residual‖ ^ 2 - 2 / 5 * (featureMass * mass)) :
    missing wave part mass unit ≤ mass / 8 := by
  obtain ⟨gap_le, error_le⟩ := slight.gap_le total_nonneg
  obtain ⟨gain_ge, root_ge, root_le⟩ := numbers.root_mem
  have gain_pos := orthogonal.mass_pos
  have gain_sq := Real.sq_sqrt gain_pos.le
  have root_sq := Real.sq_sqrt waves.mass_pos.le
  have gap_nonneg := slight.gap_nonneg
  have error_nonneg := slight.error_nonneg
  obtain ⟨low, bound, strength, bounded, low_ge, bound_le, strength_le⟩ :=
    near_bounds parts waves orthogonal numbers total_nonneg near slight
  have volume_nonneg := volumeOf_nonneg (vectorsOf unit)
  have volume_eq : volumeOf (vectorsOf unit) = volume3 unit := volumeOf_vectorsOf unit
  set gain := √featureMass
  set root := √mass
  set volume := volume3 unit
  have volume_le : volume ≤ 47 / 20 * root := by
    have h := (bounded.tripleError_mem (vectorsOf unit)).1
    rw [tripleError_vectorsOf, volume_eq] at h
    rw [volume_eq] at volume_nonneg
    by_contra large
    push Not at large
    have one := mul_le_mul_of_nonneg_right low_ge (sq_nonneg volume)
    have two := mul_le_mul_of_nonneg_right strength_le volume_nonneg
    have three := mul_le_mul_of_nonneg_left large.le (mul_nonneg gain_pos.le volume_nonneg)
    have four := mul_pos gain_pos waves.mass_pos
    nlinarith
  rw [volume_eq] at volume_nonneg
  set value := tensorOf (contribution features unit) with value_eq
  set wrong := formOf (other - features) (vectorsOf unit).1 (vectorsOf unit).2.1
    (vectorsOf unit).2.2 with wrong_eq
  set target := tensorOf (formData features wave part) with target_eq
  have split : tensorOf (contribution other unit) = value + wrong := by
    rw [← formOf_vectorsOf, formOf_split features other, formOf_vectorsOf]
  have length : ‖vectorsOf unit |>.1‖ * ‖(vectorsOf unit).2.1‖ * ‖(vectorsOf unit).2.2‖ = volume :=
    volume_eq
  have wrong_le : ‖wrong‖ ≤ gap * volume := by
    have h := near.isTriple.norm_le (vectorsOf unit).1 (vectorsOf unit).2.1 (vectorsOf unit).2.2
    rwa [length] at h
  have common := (abs_le.mp (near.hasStrength parts waves orthogonal (vectorsOf unit).1
    (vectorsOf unit).2.1 (vectorsOf unit).2.2)).2
  rw [length] at common
  have value_sq : ‖value‖ ^ 2 = featureMass * volume ^ 2 := norm_contribution_sq orthogonal unit
  have value_le : ‖value‖ ≤ gain * volume := by
    refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by positivity))
    rw [value_sq, mul_pow, gain_sq]
  have near_target : ‖tensorOf residual - target‖ ≤ error := near.residual
  have actual : dataError other residual unit - 1 / 2 * ‖tensorOf residual‖ ^ 2 =
      1 / 2 * ‖value + wrong‖ ^ 2 - ⟪tensorOf residual, value + wrong⟫ := by
    rw [← tripleError_vectorsOf, tripleError, formOf_vectorsOf, split, norm_sub_sq_real,
      real_inner_comm]
    ring
  have ideal := dataError_formData (wave := wave) (part := part) (mass := mass) orthogonal unit
  rw [← tripleError_vectorsOf, tripleError, formOf_vectorsOf, norm_sub_sq_real, real_inner_comm,
    ← value_eq, ← target_eq] at ideal
  have rewrite : ⟪tensorOf residual, value + wrong⟫ = ⟪target, value⟫ + ⟪target, wrong⟫ +
      ⟪tensorOf residual - target, value⟫ + ⟪tensorOf residual - target, wrong⟫ := by
    simp only [inner_sub_left, inner_add_right]
    ring
  rw [rewrite, norm_add_sq_real] at actual
  have first := (neg_le_abs _).trans ((abs_real_inner_le_norm value wrong).trans
    (mul_le_mul value_le wrong_le (norm_nonneg _) (by positivity)))
  have second := (real_inner_le_norm (tensorOf residual - target) value).trans
    (mul_le_mul near_target value_le (norm_nonneg _) error_nonneg)
  have third := (real_inner_le_norm (tensorOf residual - target) wrong).trans
    (mul_le_mul near_target wrong_le (norm_nonneg _) error_nonneg)
  have fourth := sq_nonneg ‖wrong‖
  have volume_sq : volume ^ 2 ≤ 221 / 40 * mass := by
    have := pow_le_pow_left₀ volume_nonneg volume_le 2
    rw [mul_pow, root_sq] at this
    linarith [waves.mass_pos]
  have gain_le : gain ≤ featureMass := by nlinarith
  have one : gain * volume * (gap * volume) ≤ 221 / 36000 * (featureMass * mass) := by
    calc _ = gain * (gap * volume ^ 2) := by ring
      _ ≤ featureMass * (1 / 900 * (221 / 40 * mass)) := by gcongr
      _ = _ := by ring
  have two : gain * root * gap * volume ≤ 47 / 18000 * (featureMass * mass) := by
    calc _ = gain * (gap * (root * volume)) := by ring
      _ ≤ featureMass * (1 / 900 * (root * (47 / 20 * root))) := by gcongr
      _ = 47 / 18000 * (featureMass * root ^ 2) := by ring
      _ = _ := by rw [root_sq]
  have root_small : root ≤ 10 / 97 * mass := by
    rw [← root_sq]
    nlinarith
  have three : error * (gain * volume) ≤ 47 / 6014 * (featureMass * mass) := by
    calc _ ≤ 1 / 31 * (featureMass * (47 / 20 * (10 / 97 * mass))) := by
          gcongr
          exact volume_le.trans (by linarith)
      _ = _ := by ring
  have four : error * (gap * volume) ≤ 1 / 900 * (error * (gain * volume)) := by
    have : gap * volume ≤ 1 / 900 * (gain * volume) := by
      have := mul_le_mul_of_nonneg_right gap_le volume_nonneg
      have := mul_le_mul_of_nonneg_right gain_ge volume_nonneg
      linarith
    have := mul_le_mul_of_nonneg_left this error_nonneg
    linarith
  have product := mul_pos gain_pos waves.mass_pos
  have total_le : featureMass * missing wave part mass unit ≤ featureMass * mass / 8 := by
    linarith
  have := le_of_mul_le_mul_left (total_le.trans_eq (mul_div_assoc _ _ _)) gain_pos
  exact this

end Transformer.TwoBases.SelfFound
