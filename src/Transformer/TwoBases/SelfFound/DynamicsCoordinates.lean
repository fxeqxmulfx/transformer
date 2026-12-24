module

public import Transformer.TwoBases.SelfFound.DynamicsUnit

/-!
# The loss of one unit in the amounts of its characters

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the loss `unitLoss` of one unit.

* `amountsEquiv`: passing to the amounts of the characters is a rotation of the space of weights,
  so gradient descent does not see it (`DynamicsRotation`).
* `correlation_eq_sum_amounts`: the correlation of the unit with the labels, the sum of
  `left x · right y · out (x + turn y)` over the questions, is `√|G|` times the sum over the
  characters of the products of the three amounts.
* `unitLoss_eq_modeLoss`: the loss of the unit is `|G|² / 2` plus `modeLoss` of its amounts, with
  gain `√|G|`. The training never uses this. It is how the proofs read the loss.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The functions with given amounts of characters. -/
noncomputable def fromAmounts (turn : G ≃+ G) (values : RoleWeights (AddChar G ℂ)) :
    RoleWeights G :=
  WithLp.toLp 2 fun place => (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
    ∑ character : AddChar G ℂ, character (roleTurn turn place.1 place.2) *
      values (place.1, character)

/-- The functions are rebuilt from their amounts. -/
lemma fromAmounts_amounts (turn : G ≃+ G) (weights : RoleWeights G) :
    fromAmounts turn (amounts turn weights) = weights :=
  PiLp.ext fun place => (eq_sum_amounts turn weights place.1 place.2).symm

omit [DecidableEq G] in
/-- The amounts of rebuilt functions are the given ones. -/
lemma amounts_fromAmounts (turn : G ≃+ G) (values : RoleWeights (AddChar G ℂ)) :
    amounts turn (fromAmounts turn values) = values := by
  have hroot : ((√(Fintype.card G : ℝ) : ℝ) : ℂ) ≠ 0 := by
    exact_mod_cast (sqrt_card_pos (G := G)).ne'
  ext ⟨role, character⟩
  simp only [amounts, fromAmounts, Finset.mul_sum]
  rw [Finset.sum_comm]
  have h : ∀ other : AddChar G ℂ, ∑ element, (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
      (conj (character (roleTurn turn role element)) * ((√(Fintype.card G : ℝ) : ℂ)⁻¹ *
        (other (roleTurn turn role element) * values (role, other)))) =
      if other = character then values (role, other) else 0 := fun other => by
    calc _ = (√(Fintype.card G : ℝ) : ℂ)⁻¹ * (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
          values (role, other) * ∑ element, other (roleTurn turn role element) *
            conj (character (roleTurn turn role element)) := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun _ _ => by ring
      _ = _ := by
          rw [sum_place_mul_conj, ← sqrt_card_mul_self]
          split_ifs
          · field_simp
          · simp
  simp_rw [h]
  simp

/-- **The change to the amounts of the characters is a rotation** of the space of weights. -/
noncomputable def amountsEquiv (turn : G ≃+ G) :
    RoleWeights G ≃ₗᵢ[ℝ] RoleWeights (AddChar G ℂ) where
  toFun := amounts turn
  invFun := fromAmounts turn
  left_inv := fromAmounts_amounts turn
  right_inv := amounts_fromAmounts turn
  map_add' first second := by
    ext place
    simp [amounts, mul_add, Finset.sum_add_distrib]
  map_smul' factor weights := by
    ext place
    simp [amounts, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  norm_map' weights := by
    refine (pow_left_inj₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).1 ?_
    show ‖amounts turn weights‖ ^ 2 = ‖weights‖ ^ 2
    simp only [norm_sq_eq_roleSquare, roleSquare_amounts]

/-- The rotation gives the amounts. -/
lemma amountsEquiv_apply (turn : G ≃+ G) (weights : RoleWeights G) :
    amountsEquiv turn weights = amounts turn weights := rfl

/-- **The correlation of a unit with the labels, character by character.** The label table is the
sum of one term for each character, and the unit gains from each term by the product of its three
amounts. -/
theorem correlation_eq_sum_amounts (turn : G ≃+ G) (weights : RoleWeights G) :
    ∑ first, ∑ second, weights (0, first) * weights (1, second) *
        weights (2, first + turn second) =
      √(Fintype.card G : ℝ) * ∑ character : AddChar G ℂ, amounts turn weights (0, character) *
        amounts turn weights (1, character) * amounts turn weights (2, character) := by
  have hroot : ((√(Fintype.card G : ℝ) : ℝ) : ℂ) ≠ 0 := by
    exact_mod_cast (sqrt_card_pos (G := G)).ne'
  have h : ∀ first second, weights (0, first) * weights (1, second) *
      weights (2, first + turn second) = ∑ character : AddChar G ℂ,
        conj (character first) * weights (0, first) *
          (conj (character (turn second)) * weights (1, second) *
            ((√(Fintype.card G : ℝ) : ℂ)⁻¹ * amounts turn weights (2, character))) :=
      fun first second => by
    rw [eq_sum_amounts turn weights 2, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun character _ => ?_
    have : character (roleTurn turn 2 (first + turn second)) =
        conj (character first) * conj (character (turn second)) := by
      show character (-(first + turn second)) = _
      rw [AddChar.map_neg_eq_conj, AddChar.map_add_eq_mul, map_mul]
    rw [this]
    ring
  simp_rw [h, Finset.mul_sum]
  rw [Finset.sum_congr rfl fun first _ => Finset.sum_comm, Finset.sum_comm]
  refine Finset.sum_congr rfl fun character _ => ?_
  have h0 : amounts turn weights (0, character) = (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
      ∑ element, conj (character element) * weights (0, element) := rfl
  have h1 : amounts turn weights (1, character) = (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
      ∑ element, conj (character (turn element)) * weights (1, element) := rfl
  simp only [← Finset.sum_mul, ← Finset.mul_sum]
  rw [h0, h1]
  field_simp

/-- **The loss of one unit in the amounts of its characters.** -/
theorem unitLoss_eq_modeLoss (turn : G ≃+ G) (decay : ℝ) (weights : RoleWeights G) :
    unitLoss turn decay weights = (Fintype.card G : ℝ) ^ 2 / 2 +
      modeLoss √(Fintype.card G : ℝ) decay (amountsEquiv turn weights) := by
  have hanswer : ∀ first second, ∑ answer,
      ‖weights (0, first) * weights (1, second) * weights (2, answer) -
        if answer = first + turn second then 1 else 0‖ ^ 2 =
      ‖weights (0, first)‖ ^ 2 * ‖weights (1, second)‖ ^ 2 * roleSquare weights 2 -
        2 * (weights (0, first) * weights (1, second) * weights (2, first + turn second)).re + 1 :=
    fun first second => by
      have h : ∀ answer, ‖weights (0, first) * weights (1, second) * weights (2, answer) -
          if answer = first + turn second then 1 else 0‖ ^ 2 =
          ‖weights (0, first)‖ ^ 2 * ‖weights (1, second)‖ ^ 2 * ‖weights (2, answer)‖ ^ 2 +
            if answer = first + turn second then
              1 - 2 * (weights (0, first) * weights (1, second) * weights (2, answer)).re
            else 0 := fun answer => by
        rw [← mul_pow, ← mul_pow, ← norm_mul, ← norm_mul]
        split_ifs
        · rw [Complex.sq_norm, Complex.sq_norm, Complex.normSq_sub]
          simp
          ring
        · simp
      simp_rw [h]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_ite_eq' univ (first + turn second)]
      simp [roleSquare]
      ring
  simp only [unitLoss, unitScores, Finset.univ_unique, Finset.sum_singleton]
  simp_rw [hanswer]
  have hproduct : ∑ first, ∑ second,
      ‖weights (0, first)‖ ^ 2 * ‖weights (1, second)‖ ^ 2 * roleSquare weights 2 =
      roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2 := by
    simp only [roleSquare, ← Finset.sum_mul, ← Finset.mul_sum]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hproduct]
  rw [Finset.sum_congr rfl fun first _ => (Complex.re_sum _ _).symm, ← Complex.re_sum]
  rw [correlation_eq_sum_amounts, modeLoss, amountsEquiv_apply, roleSquare_amounts,
    roleSquare_amounts, roleSquare_amounts, Complex.re_ofReal_mul, norm_sq_eq_roleSquare]
  simp
  ring

end Transformer.TwoBases.SelfFound
