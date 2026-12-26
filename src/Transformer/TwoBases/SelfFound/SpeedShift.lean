module

public import Transformer.TwoBases.SelfFound.SpeedNear

/-!
# How much slightly wrong features and labels change the gradient

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast. In a layer that is trained for finitely many steps a unit follows the gradient for features
and a residual that are only near the exact ones (`IsNear`).

`lengthSq_slope_shift_le` compares the two gradients at the same unit, for the forms of `SpeedForm`,
and `lengthSq_gradient_shift_le` puts the numbers of a layer in.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

section Forms

variable {X Y Z H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y]
  [InnerProductSpace ℝ Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [NormedAddCommGroup H]
  [InnerProductSpace ℝ H] {form other difference : X → Y → Z → H} {target moved : H}
  {point slope shifted : X × Y × Z} {bound gap common error reach : ℝ}

/-- **Two gradients at the same point**, for two forms and two targets that are near. -/
lemma lengthSq_slope_shift_le
    (split : ∀ first second third,
      other first second third = form first second third + difference first second third)
    (triple : IsTriple form bound) (small : IsTriple difference gap)
    (common_nonneg : 0 ≤ common) (strong : HasStrength difference target common)
    (near : ‖moved - target‖ ≤ error) (slopes : IsSlope form target point slope)
    (slopes' : IsSlope other moved point shifted) (inside : Within reach point) :
    lengthSq (slope - shifted) ≤ 3 * (reach ^ 2 * ((bound + gap) * gap * reach ^ 3 + common +
      error * gap + bound * (gap * reach ^ 3 + error))) ^ 2 := by
  have reach_nonneg := inside.reach_nonneg
  have bound_nonneg := triple.bound_nonneg
  have gap_nonneg := small.bound_nonneg
  have error_nonneg := (norm_nonneg _).trans near
  set total := reach ^ 2 * ((bound + gap) * gap * reach ^ 3 + common + error * gap +
    bound * (gap * reach ^ 3 + error)) with total_eq
  have total_nonneg : 0 ≤ total := by positivity
  set value := form point.1 point.2.1 point.2.2 with value_eq
  set drift := difference point.1 point.2.1 point.2.2 with drift_eq
  have value_le : ‖value‖ ≤ bound * reach ^ 3 :=
    (triple.norm_le_of_le inside.first inside.second inside.third).trans_eq (by ring)
  have drift_le : ‖drift‖ ≤ gap * reach ^ 3 :=
    (small.norm_le_of_le inside.first inside.second inside.third).trans_eq (by ring)
  have core {one two : H} {size : ℝ} (size_nonneg : 0 ≤ size)
      (one_le : ‖one‖ ≤ bound * (reach ^ 2 * size)) (two_le : ‖two‖ ≤ gap * (reach ^ 2 * size))
      (shared : |⟪target, two⟫| ≤ common * (reach ^ 2 * size)) :
      ⟪value - target, one⟫ - ⟪value + drift - moved, one + two⟫ ≤ total * size := by
    have own : ⟪value - target, one⟫ - ⟪value + drift - moved, one + two⟫ =
        ⟪moved - target, one⟫ - ⟪drift, one⟫ - ⟪value + drift, two⟫ + ⟪target, two⟫ +
          ⟪moved - target, two⟫ := by
      simp only [inner_sub_left, inner_add_left, inner_add_right]
      ring
    have first := (real_inner_le_norm (moved - target) one).trans
      (mul_le_mul near one_le (norm_nonneg _) error_nonneg)
    have second := (neg_le_abs _).trans ((abs_real_inner_le_norm drift one).trans
      (mul_le_mul drift_le one_le (norm_nonneg _) (by positivity)))
    have third := (neg_le_abs _).trans ((abs_real_inner_le_norm (value + drift) two).trans
      (mul_le_mul ((norm_add_le _ _).trans (add_le_add value_le drift_le)) two_le (norm_nonneg _)
        (by positivity)))
    have fourth := (le_abs_self _).trans shared
    have fifth := (real_inner_le_norm (moved - target) two).trans
      (mul_le_mul near two_le (norm_nonneg _) error_nonneg)
    rw [own, total_eq]
    linarith
  have product {one two size : ℝ} (one_nonneg : 0 ≤ one) (two_nonneg : 0 ≤ two)
      (size_nonneg : 0 ≤ size) (one_le : one ≤ reach) (two_le : two ≤ reach) :
      one * two * size ≤ reach ^ 2 * size :=
    mul_le_mul_of_nonneg_right ((mul_le_mul one_le two_le two_nonneg reach_nonneg).trans_eq
      (sq reach).symm) size_nonneg
  have combine {one two : H} {first second third size : ℝ}
      (one_le : ‖one‖ ≤ bound * (first * second * third))
      (two_le : ‖two‖ ≤ gap * (first * second * third))
      (shared : |⟪target, two⟫| ≤ common * (first * second * third)) (size_nonneg : 0 ≤ size)
      (le : first * second * third ≤ reach ^ 2 * size) :
      ⟪value - target, one⟫ - ⟪value + drift - moved, one + two⟫ ≤ total * size :=
    core size_nonneg (one_le.trans (mul_le_mul_of_nonneg_left le bound_nonneg))
      (two_le.trans (mul_le_mul_of_nonneg_left le gap_nonneg))
      (shared.trans (mul_le_mul_of_nonneg_left le common_nonneg))
  have first : ‖(slope - shifted).1‖ ≤ total := by
    refine norm_le_of_pairing total_nonneg ?_
    set change := (slope - shifted).1
    have pair : ⟪change, change⟫ = ⟪slope.1, change⟫ - ⟪shifted.1, change⟫ :=
      inner_sub_left _ _ _
    rw [pair, slopes.first, slopes'.first,
      split, split, ← value_eq, ← drift_eq]
    refine combine (triple.norm_le _ _ _) (small.norm_le _ _ _) (strong _ _ _) (norm_nonneg _) ?_
    have h := product (norm_nonneg _) (norm_nonneg _) (norm_nonneg change) inside.second
      inside.third
    exact (by ring_nf : _ = _).trans_le h
  have second : ‖(slope - shifted).2.1‖ ≤ total := by
    refine norm_le_of_pairing total_nonneg ?_
    set change := (slope - shifted).2.1
    have pair : ⟪change, change⟫ = ⟪slope.2.1, change⟫ - ⟪shifted.2.1, change⟫ :=
      inner_sub_left _ _ _
    rw [pair, slopes.second,
      slopes'.second, split, split, ← value_eq, ← drift_eq]
    refine combine (triple.norm_le _ _ _) (small.norm_le _ _ _) (strong _ _ _) (norm_nonneg _) ?_
    have h := product (norm_nonneg _) (norm_nonneg _) (norm_nonneg change) inside.first inside.third
    exact (by ring_nf : _ = _).trans_le h
  have third : ‖(slope - shifted).2.2‖ ≤ total := by
    refine norm_le_of_pairing total_nonneg ?_
    set change := (slope - shifted).2.2
    have pair : ⟪change, change⟫ = ⟪slope.2.2, change⟫ - ⟪shifted.2.2, change⟫ :=
      inner_sub_left _ _ _
    rw [pair, slopes.third,
      slopes'.third, split, split, ← value_eq, ← drift_eq]
    refine combine (triple.norm_le _ _ _) (small.norm_le _ _ _) (strong _ _ _) (norm_nonneg _) ?_
    exact product (norm_nonneg _) (norm_nonneg _) (norm_nonneg change) inside.first inside.second
  rw [lengthSq]
  linarith [pow_le_pow_left₀ (norm_nonneg _) first 2, pow_le_pow_left₀ (norm_nonneg _) second 2,
    pow_le_pow_left₀ (norm_nonneg _) third 2]

end Forms

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {labels residual : D → B → A → ℂ} {mass featureMass gap error reach : ℝ}
  {unit : ProductUnit A B A}

/-- Features and a residual that are near the exact ones. -/
structure IsNear (features other : D → A → ℂ) (labels residual : D → B → A → ℂ) (gap error : ℝ) :
    Prop where
  /-- The features are. -/
  features : featureSize (other - features) ≤ gap
  /-- The residual is. -/
  residual : ‖tensorOf (residual - labels)‖ ≤ error

omit [Fintype I] [DecidableEq A] [DecidableEq I] [Fintype B] [Fintype D] in
/-- What a unit adds to the scores for the two features. -/
lemma formOf_split (features other : D → A → ℂ) (first : EuclideanSpace ℂ A)
    (second : EuclideanSpace ℂ B) (third : EuclideanSpace ℂ A) :
    formOf other first second third =
      formOf features first second third + formOf (other - features) first second third := by
  rw [formOf, formOf, formOf, ← tensorOf_add]
  refine congrArg tensorOf (funext fun d => funext fun b => funext fun c => ?_)
  simp only [Pi.add_apply, contribution_eq]
  rw [readThrough_sub other features]
  simp only [Pi.add_apply]
  ring

omit [Fintype I] [DecidableEq A] [DecidableEq I] in
/-- What the wrong part of the features adds is small. -/
lemma IsNear.isTriple (near : IsNear features other labels residual gap error) :
    IsTriple (formOf (other - features) (B := B) (C := A)) gap :=
  isTriple_formOf ((featureSize_nonneg _).trans near.features) fun left =>
    (size_readThrough_le _ left).trans
      (mul_le_mul_of_nonneg_right near.features (size_nonneg _))

/-- It has little in common with the labels. -/
lemma IsNear.hasStrength (near : IsNear features other labels residual gap error)
    (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) :
    HasStrength (formOf (other - features)) (tensorOf (formData features wave part))
      (√featureMass * √mass * gap) := fun first second third => by
  have h := abs_inner_formData_le orthogonal parts waves
    (readThrough (other - features) first.ofLp) second.ofLp third.ofLp
  rw [← norm_toLp second.ofLp, ← norm_toLp third.ofLp] at h
  have value := near.isTriple.norm_le first second third
  rw [norm_formOf] at value
  refine h.trans ((mul_le_mul_of_nonneg_left value
    (mul_nonneg (Real.sqrt_nonneg featureMass) (Real.sqrt_nonneg mass))).trans_eq ?_)
  ring

end Transformer.TwoBases.SelfFound
