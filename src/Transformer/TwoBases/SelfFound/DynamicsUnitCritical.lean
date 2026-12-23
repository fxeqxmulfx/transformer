module

public import Transformer.TwoBases.SelfFound.DynamicsCharacter
public import Transformer.TwoBases.SelfFound.DynamicsMinimum
public import Transformer.TwoBases.SelfFound.DynamicsRotation

/-!
# The landscape of one unit on the plain labels

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. The loss is `unitLoss`, the squared error of one product unit on the plain labels of any
finite commutative group, plus weight decay; it names no character.

* `unit_critical_cases`: every critical point is the empty unit, a unit that carries one character,
  or a strict saddle.
* `unit_isLocalMin_iff`: the local minima are the units that carry one character and, with weight
  decay, the empty unit.
* `unit_isMinOn_iff`: without decay the global minima are exactly the units that carry one
  character, with strength `1`.

What is left out: the one decay with `256 decay³ = 27 |G|²`, at which the two solutions of the
balance of one character meet.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Transformer.Landscape.SaddleAvoidance

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The loss of one unit is a polynomial in the real and imaginary parts of its weights. -/
lemma analyticOnNhd_unitLoss (turn : G ≃+ G) (decay : ℝ) :
    AnalyticOnNhd ℝ (unitLoss turn decay) Set.univ := by
  rw [funext (unitLoss_eq_modeLoss turn decay)]
  exact analyticOnNhd_const.add ((analyticOnNhd_modeLoss _ decay).comp
    ((amountsEquiv turn).toContinuousLinearEquiv.toContinuousLinearMap.analyticOnNhd Set.univ)
    (Set.mapsTo_univ _ _))

/-- The loss in coordinates is differentiable. -/
lemma differentiable_modeLoss {mode : Type*} [Fintype mode] (gain decay : ℝ) :
    Differentiable ℝ (modeLoss (mode := mode) gain decay) :=
  ((analyticOnNhd_modeLoss gain decay).contDiff (n := 1)).differentiable one_ne_zero

omit [AddCommGroup G] [DecidableEq G] in
/-- The fourth power of the gain. -/
lemma sqrt_card_pow_four : √(Fintype.card G : ℝ) ^ 4 = (Fintype.card G : ℝ) ^ 2 := by
  have h := Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) (Fintype.card G))
  calc √(Fintype.card G : ℝ) ^ 4 = (√(Fintype.card G : ℝ) ^ 2) ^ 2 := by ring
    _ = _ := by rw [h]

/-- **Every critical point of the loss of one unit** is the empty unit, a unit that carries one
character, or a strict saddle. -/
theorem unit_critical_cases (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * (Fintype.card G : ℝ) ^ 2) {weights : RoleWeights G}
    (critical : gradient (unitLoss turn decay) weights = 0) :
    weights = 0 ∨
      (∃ character strength scale,
        CarriesCharacter turn decay weights character strength scale) ∨
      IsStrictSaddle (unitLoss turn decay) weights := by
  have hsame := unitLoss_eq_modeLoss turn decay
  have hcritical := (gradient_rotation_eq_zero_iff (differentiable_modeLoss _ decay) hsame
    weights).1 critical
  rcases critical_cases sqrt_card_pos decay_nonneg (by rwa [sqrt_card_pow_four]) hcritical with
    h | ⟨character, amount, h⟩ | h
  · exact Or.inl ((amountsEquiv turn).map_eq_zero_iff.1 h)
  · refine Or.inr (Or.inl ⟨character, amount / √(Fintype.card G : ℝ), ?_⟩)
    rw [← settledOn_amounts_iff, div_mul_cancel₀ _ (sqrt_card_pos (G := G)).ne']
    exact h
  · exact Or.inr (Or.inr (isStrictSaddle_rotation (analyticOnNhd_modeLoss _ decay).contDiff
      hsame h))

example := unit_critical_cases (AddEquiv.refl (ZMod 97)) (decay := 1) zero_le_one
  (by rw [ZMod.card]; norm_num) (weights := 0) (by
    have h := (isLocalMin_rotation_iff (unitLoss_eq_modeLoss (AddEquiv.refl (ZMod 97)) 1) 0).2 (by
      rw [map_zero]
      exact isLocalMin_zero sqrt_card_pos one_pos)
    rw [gradient, h.fderiv_eq_zero, map_zero])

/-- **A unit that carries one character is a local minimum.** -/
theorem CarriesCharacter.isLocalMin
 {turn : G ≃+ G} {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {weights : RoleWeights G} {character : AddChar G ℂ} {strength : ℝ} {scale : Fin 3 → ℂ}
    (carries : CarriesCharacter turn decay weights character strength scale) :
    IsLocalMin (unitLoss turn decay) weights :=
  (isLocalMin_rotation_iff (unitLoss_eq_modeLoss turn decay) weights).2
    (SettledOn.isLocalMin sqrt_card_pos decay_nonneg
      ((settledOn_amounts_iff turn decay weights character strength).2 ⟨scale, carries⟩))

example := (carries_plain (AddEquiv.refl (ZMod 97)) 1).isLocalMin le_rfl

/-- **The local minima of the loss of one unit** are the units that carry one character and, with
weight decay, the empty unit. -/
theorem unit_isLocalMin_iff (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * (Fintype.card G : ℝ) ^ 2) (weights : RoleWeights G) :
    IsLocalMin (unitLoss turn decay) weights ↔
      (0 < decay ∧ weights = 0) ∨ ∃ character strength scale,
        CarriesCharacter turn decay weights character strength scale := by
  constructor
  · intro hmin
    have hcritical : gradient (unitLoss turn decay) weights = 0 := by
      rw [gradient, hmin.fderiv_eq_zero, map_zero]
    rcases unit_critical_cases turn decay_nonneg generic hcritical with h | h | h
    · rcases decay_nonneg.eq_or_lt with hdecay | hdecay
      · subst hdecay h
        refine absurd ?_ (not_isLocalMin_zero (mode := AddChar G ℂ) (sqrt_card_pos (G := G)))
        have := (isLocalMin_rotation_iff (unitLoss_eq_modeLoss turn 0) 0).1 hmin
        rwa [map_zero] at this
      · exact Or.inl ⟨hdecay, h⟩
    · exact Or.inr h
    · exact absurd h (not_isStrictSaddle_of_isLocalMin (analyticOnNhd_unitLoss turn decay).contDiff
        hmin)
  · rintro (⟨hdecay, rfl⟩ | ⟨character, strength, scale, carries⟩)
    · refine (isLocalMin_rotation_iff (unitLoss_eq_modeLoss turn decay) 0).2 ?_
      rw [map_zero]
      exact isLocalMin_zero sqrt_card_pos hdecay
    · exact carries.isLocalMin decay_nonneg

example := unit_isLocalMin_iff (AddEquiv.refl (ZMod 97)) (decay := 1) zero_le_one
  (by rw [ZMod.card]; norm_num) 0

omit [DecidableEq G] in
/-- Without decay the strength is `1`. -/
lemma CarriesCharacter.strength_eq_one {turn : G ≃+ G} {weights : RoleWeights G}
    {character : AddChar G ℂ} {strength : ℝ} {scale : Fin 3 → ℂ}
    (carries : CarriesCharacter turn 0 weights character strength scale) : strength = 1 := by
  have h1 := carries.balance 0
  have h2 : strength ≠ 0 := by linarith [carries.large]
  rw [zero_mul, add_zero, sq] at h1
  exact mul_right_cancel₀ h2 (h1.trans (one_mul _).symm)

/-- **Without weight decay the best single units are exactly those that carry one character**, each
with strength `1`: all characters are equally good. -/
theorem unit_isMinOn_iff (turn : G ≃+ G) (weights : RoleWeights G) :
    IsMinOn (unitLoss turn 0) Set.univ weights ↔ ∃ character scale,
      CarriesCharacter turn 0 weights character 1 scale := by
  constructor
  · intro hmin
    have h := (unit_isLocalMin_iff turn le_rfl (by simp) weights).1
      (hmin.isLocalMin Filter.univ_mem)
    simp only [lt_self_iff_false, false_and, false_or] at h
    obtain ⟨character, strength, scale, carries⟩ := h
    exact ⟨character, scale, carries.strength_eq_one ▸ carries⟩
  · rintro ⟨character, scale, carries⟩
    have h := SettledOn.isMinOn (sqrt_card_pos (G := G))
      ((settledOn_amounts_iff turn 0 weights character 1).2 ⟨scale, carries⟩)
    refine isMinOn_univ_iff.2 fun other => ?_
    rw [unitLoss_eq_modeLoss, unitLoss_eq_modeLoss]
    exact add_le_add_right (isMinOn_univ_iff.1 h _) _

end Transformer.TwoBases.SelfFound
