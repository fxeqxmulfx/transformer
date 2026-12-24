module

public import Transformer.TwoBases.SelfFound.DynamicsTraining

/-!
# The labels prefer no character

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the loss `unitLoss` of one unit on the plain labels.

Multiply the three functions of a unit by a character `ω`, each read as the unit reads its place:
`ω x` for the first input, `ω (turn y)` for the second, the conjugate for the answer. At the right
answer the three phases cancel, and at a wrong answer only the size of the score counts. So the
loss does not change (`unitLoss_characterPhase`), and a unit that carries `χ` becomes one that
carries `χ ω` (`CarriesCharacter.turned`; the group of characters is written with `+`). A unit
carries at most one character (`CarriesCharacter.unique`).

`turnPhases` turns every weight by a phase of its own. It is a rotation of the space of weights.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

section Turn

variable {index : Type*} [Fintype index]

/-- Every weight turned by its own phase. -/
noncomputable def turnPhases (phase : Fin 3 × index → ℂ) (unit : ∀ place, ‖phase place‖ = 1) :
    RoleWeights index ≃ₗᵢ[ℝ] RoleWeights index where
  toFun weights := WithLp.toLp 2 fun place => phase place * weights place
  invFun weights := WithLp.toLp 2 fun place => conj (phase place) * weights place
  map_add' first second := by
    ext place
    simp [mul_add]
  map_smul' factor weights := by
    ext place
    simp
    ring
  left_inv weights := by
    ext place
    show conj (phase place) * (phase place * weights place) = weights place
    rw [← mul_assoc, Complex.conj_mul', unit]
    simp
  right_inv weights := by
    ext place
    show phase place * (conj (phase place) * weights place) = weights place
    rw [← mul_assoc, Complex.mul_conj', unit]
    simp
  norm_map' weights := by
    refine (pow_left_inj₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).1 ?_
    rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
    refine Finset.sum_congr rfl fun place _ => ?_
    show ‖phase place * weights place‖ ^ 2 = _
    rw [norm_mul, unit, one_mul]

/-- One weight after the turn. -/
lemma turnPhases_apply (phase : Fin 3 × index → ℂ) (unit : ∀ place, ‖phase place‖ = 1)
    (weights : RoleWeights index) (place : Fin 3 × index) :
    turnPhases phase unit weights place = phase place * weights place := rfl

end Turn

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The phases of one character, read by each role as the unit reads its input. -/
noncomputable def characterPhase (turn : G ≃+ G) (character : AddChar G ℂ) (place : Fin 3 × G) :
    ℂ := character (roleTurn turn place.1 place.2)

omit [DecidableEq G] in
/-- The values of a character are phases. -/
lemma norm_characterPhase (turn : G ≃+ G) (character : AddChar G ℂ) (place : Fin 3 × G) :
    ‖characterPhase turn character place‖ = 1 := AddChar.norm_apply _ _

/-- **The loss does not see the phases of a character.** The `0 +` is the constant of
`gradient_rotation`. -/
theorem unitLoss_characterPhase (turn : G ≃+ G) (decay : ℝ) (character : AddChar G ℂ)
    (weights : RoleWeights G) :
    unitLoss turn decay weights = 0 + unitLoss turn decay
      (turnPhases (characterPhase turn character) (norm_characterPhase turn character)
        weights) := by
  rw [zero_add, unitLoss, unitLoss, LinearIsometryEquiv.norm_map]
  congr 2
  refine Finset.sum_congr rfl fun first _ => Finset.sum_congr rfl fun second _ =>
    Finset.sum_congr rfl fun answer _ => ?_
  simp only [unitScores, Finset.univ_unique, Finset.sum_singleton, turnPhases_apply]
  have h0 : characterPhase turn character (0, first) = character first := rfl
  have h1 : characterPhase turn character (1, second) = character (turn second) := rfl
  have h2 : characterPhase turn character (2, answer) = character (-answer) := rfl
  have hphase : character first * character (turn second) * character (-answer) =
      character (first + turn second - answer) := by
    rw [← AddChar.map_add_eq_mul, ← AddChar.map_add_eq_mul, sub_eq_add_neg]
  have hproduct : characterPhase turn character (0, first) * weights (0, first) *
      (characterPhase turn character (1, second) * weights (1, second)) *
      (characterPhase turn character (2, answer) * weights (2, answer)) =
      character (first + turn second - answer) *
        (weights (0, first) * weights (1, second) * weights (2, answer)) := by
    rw [h0, h1, h2, ← hphase]
    ring
  rw [hproduct]
  split_ifs with h
  · rw [h, sub_self, AddChar.map_zero_eq_one, one_mul]
  · rw [sub_zero, sub_zero, norm_mul (character _), AddChar.norm_apply, one_mul]

omit [DecidableEq G] in
/-- **Turning the start by a character turns the character that is found.** -/
theorem CarriesCharacter.turned {turn : G ≃+ G} {decay strength : ℝ} {weights : RoleWeights G}
    {character : AddChar G ℂ} {scale : Fin 3 → ℂ}
    (carries : CarriesCharacter turn decay weights character strength scale)
    (other : AddChar G ℂ) :
    CarriesCharacter turn decay
      (turnPhases (characterPhase turn other) (norm_characterPhase turn other) weights)
      (character + other) strength scale where
  first element := by
    rw [turnPhases_apply, carries.first, AddChar.add_apply]
    show other element * _ = _
    ring
  second element := by
    rw [turnPhases_apply, carries.second, AddChar.add_apply]
    show other (turn element) * _ = _
    ring
  answer element := by
    rw [turnPhases_apply, carries.answer, AddChar.add_apply, map_mul]
    show other (-element) * _ = _
    rw [AddChar.map_neg_eq_conj]
    ring
  product := carries.product
  large := carries.large
  balance := carries.balance

example := (carries_plain (AddEquiv.refl (ZMod 97)) 0).turned ZMod.stdAddChar

omit [DecidableEq G] in
/-- **A unit carries at most one character.** -/
theorem CarriesCharacter.unique {turn : G ≃+ G} {decay firstStrength secondStrength : ℝ}
    {weights : RoleWeights G} {first second : AddChar G ℂ} {firstScale secondScale : Fin 3 → ℂ}
    (one : CarriesCharacter turn decay weights first firstStrength firstScale)
    (two : CarriesCharacter turn decay weights second secondStrength secondScale) :
    first = second := by
  have hequal : firstScale 0 = secondScale 0 := by
    have h := (one.first 0).symm.trans (two.first 0)
    rwa [AddChar.map_zero_eq_one, AddChar.map_zero_eq_one, mul_one, mul_one] at h
  have hne : firstScale 0 ≠ 0 := fun hzero => by
    have h := one.product
    have h1 := one.large
    rw [hzero, zero_mul, zero_mul, eq_comm, div_eq_zero_iff] at h
    rcases h with h | h
    · have : firstStrength = 0 := by exact_mod_cast h
      linarith
    · exact Fintype.card_ne_zero (by exact_mod_cast h)
  refine DFunLike.ext _ _ fun element => mul_left_cancel₀ hne ?_
  rw [← one.first, two.first, hequal]

example := (carries_plain (AddEquiv.refl (ZMod 97)) 0).unique
  (carries_plain (AddEquiv.refl (ZMod 97)) 0)

end Transformer.TwoBases.SelfFound
