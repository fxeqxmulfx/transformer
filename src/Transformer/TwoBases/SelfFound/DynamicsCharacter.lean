module

public import Transformer.TwoBases.SelfFound.DynamicsCoordinates
public import Transformer.TwoBases.SelfFound.DynamicsOnePlace

/-!
# A unit that carries one character

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the loss `unitLoss` of one unit.

`CarriesCharacter` describes the unit that training ends in. Its three functions are multiples of
one character `χ`: `χ x` for the first input, `χ (turn y)` for the second, and the conjugate for the
answer. What the unit writes is `strength` times the part `χ (x + turn y - z) / |G|` that this
character has in the label table (`CarriesCharacter.scores`). Without weight decay the strength is
`1`. With decay it is the greater solution of `strength · (1 - strength)³ = decay³ / |G|²`
(`CarriesCharacter.strength_eq`).

`settledOn_amounts_iff`: a unit carries a character exactly when its amounts are settled on that one
place in the sense of `DynamicsOnePlace`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **A unit that carries one character**: its three functions are multiples `scale` of the
character, read by each role as the unit reads its place. The phases of the three multiples are free
as long as they cancel in the product. -/
structure CarriesCharacter (turn : G ≃+ G) (decay : ℝ) (weights : RoleWeights G)
    (character : AddChar G ℂ) (strength : ℝ) (scale : Fin 3 → ℂ) : Prop where
  /-- The function of the first input is a multiple of the character. -/
  first : ∀ element, weights (0, element) = scale 0 * character element
  /-- The function of the second input is a multiple of the character. -/
  second : ∀ element, weights (1, element) = scale 1 * character (turn element)
  /-- The function of the answer is a multiple of the conjugate character. -/
  answer : ∀ element, weights (2, element) = scale 2 * conj (character element)
  /-- The unit writes `strength` times the part of the labels that this character holds. -/
  product : scale 0 * scale 1 * scale 2 = strength / Fintype.card G
  /-- The strength is above a quarter; the other solution of the balance, below it, is a saddle. -/
  large : 1 / 4 < strength
  /-- The balance between the labels and the weight decay, which fixes the size of each function
  when the decay is positive. -/
  balance : ∀ role, strength ^ 2 + decay * ‖scale role‖ ^ 2 = strength

/-- The unit with given multiples of one character. -/
noncomputable def characterUnit (turn : G ≃+ G) (character : AddChar G ℂ) (scale : Fin 3 → ℂ) :
    RoleWeights G :=
  WithLp.toLp 2 fun place => scale place.1 * character (roleTurn turn place.1 place.2)

omit [DecidableEq G] in
/-- Multiples with the right product and balance make a unit that carries the character. -/
lemma carries_characterUnit (turn : G ≃+ G) (character : AddChar G ℂ) {scale : Fin 3 → ℂ}
    {decay strength : ℝ} (product : scale 0 * scale 1 * scale 2 = strength / Fintype.card G)
    (large : 1 / 4 < strength)
    (balance : ∀ role, strength ^ 2 + decay * ‖scale role‖ ^ 2 = strength) :
    CarriesCharacter turn decay (characterUnit turn character scale) character strength scale where
  first _ := rfl
  second _ := rfl
  answer element := by
    rw [← AddChar.map_neg_eq_conj]
    rfl
  product := product
  large := large
  balance := balance

omit [DecidableEq G] in
/-- Without decay the multiples `1 / |G|, 1, 1` of any character will do. -/
lemma carries_plain (turn : G ≃+ G) (character : AddChar G ℂ) :
    CarriesCharacter turn 0 (characterUnit turn character ![1 / Fintype.card G, 1, 1]) character 1
      ![1 / Fintype.card G, 1, 1] :=
  carries_characterUnit turn character (by simp) (by norm_num) (by simp)

omit [DecidableEq G] in
/-- The three functions in one formula. -/
lemma CarriesCharacter.eq_mul {turn : G ≃+ G} {decay strength : ℝ} {weights : RoleWeights G}
    {character : AddChar G ℂ} {scale : Fin 3 → ℂ}
    (carries : CarriesCharacter turn decay weights character strength scale) (role : Fin 3)
    (element : G) :
    weights (role, element) = scale role * character (roleTurn turn role element) := by
  fin_cases role
  · exact carries.first element
  · exact carries.second element
  · exact (carries.answer element).trans (by rw [← AddChar.map_neg_eq_conj]; rfl)

omit [DecidableEq G] in
/-- **What the unit writes** is `strength` times the part of the label table that belongs to its
character. -/
theorem CarriesCharacter.scores {turn : G ≃+ G} {decay strength : ℝ} {weights : RoleWeights G}
    {character : AddChar G ℂ} {scale : Fin 3 → ℂ}
    (carries : CarriesCharacter turn decay weights character strength scale)
    (first second answer : G) :
    weights (0, first) * weights (1, second) * weights (2, answer) =
      strength * (character (first + turn second - answer) / Fintype.card G) := by
  rw [carries.first, carries.second, carries.answer, sub_eq_add_neg, AddChar.map_add_eq_mul,
    AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
  linear_combination character first * character (turn second) * conj (character answer) *
    carries.product

example := (carries_plain (AddEquiv.refl (ZMod 97)) 1).scores 68 52 23

omit [DecidableEq G] in
/-- **The strength of a character under weight decay** solves
`strength · (1 - strength)³ = decay³ / |G|²`. -/
theorem CarriesCharacter.strength_eq {turn : G ≃+ G} {decay strength : ℝ}
    {weights : RoleWeights G} {character : AddChar G ℂ} {scale : Fin 3 → ℂ}
    (carries : CarriesCharacter turn decay weights character strength scale) :
    strength * (1 - strength) ^ 3 = decay ^ 3 / (Fintype.card G : ℝ) ^ 2 := by
  have hstrength : 0 < strength := by linarith [carries.large]
  have hcard : 0 < (Fintype.card G : ℝ) := Nat.cast_pos.2 Fintype.card_pos
  have hsize : ‖scale 0‖ ^ 2 * ‖scale 1‖ ^ 2 * ‖scale 2‖ ^ 2 =
      strength ^ 2 / (Fintype.card G : ℝ) ^ 2 := by
    rw [← mul_pow, ← mul_pow, ← norm_mul, ← norm_mul, carries.product, norm_div,
      Complex.norm_real, Complex.norm_natCast, div_pow, Real.norm_eq_abs, sq_abs]
  have h : ∀ role, decay * ‖scale role‖ ^ 2 = strength - strength ^ 2 := fun role => by
    linarith [carries.balance role]
  refine mul_right_cancel₀ (pow_ne_zero 2 hstrength.ne') ?_
  calc strength * (1 - strength) ^ 3 * strength ^ 2 =
      (decay * ‖scale 0‖ ^ 2) * (decay * ‖scale 1‖ ^ 2) * (decay * ‖scale 2‖ ^ 2) := by
        rw [h, h, h]
        ring
    _ = decay ^ 3 * (‖scale 0‖ ^ 2 * ‖scale 1‖ ^ 2 * ‖scale 2‖ ^ 2) := by ring
    _ = _ := by
        rw [hsize]
        ring

example := (carries_plain (AddEquiv.refl (ZMod 97)) 1).strength_eq

/-- **A unit is settled on one place of its amounts exactly when it carries that character.** -/
theorem settledOn_amounts_iff (turn : G ≃+ G) (decay : ℝ) (weights : RoleWeights G)
    (character : AddChar G ℂ) (strength : ℝ) :
    SettledOn √(Fintype.card G : ℝ) decay (amounts turn weights) character
        (strength * √(Fintype.card G : ℝ)) ↔
      ∃ scale, CarriesCharacter turn decay weights character strength scale := by
  set root := √(Fintype.card G : ℝ) with hrootdef
  have hroot : 0 < root := sqrt_card_pos
  have hroot' : (root : ℂ) ≠ 0 := by exact_mod_cast hroot.ne'
  have hsquare : root ^ 2 = Fintype.card G := Real.sq_sqrt (Nat.cast_nonneg _)
  have hsquare' : (root : ℂ) ^ 2 = Fintype.card G := by exact_mod_cast hsquare
  constructor
  · intro settled
    have hweights : ∀ role element, weights (role, element) =
        (root : ℂ)⁻¹ * amounts turn weights (role, character) *
          character (roleTurn turn role element) := fun role element => by
      rw [eq_sum_amounts turn weights role element, Finset.sum_eq_single character
        (fun other _ hother => by rw [settled.elsewhere role other hother, mul_zero]) (by simp)]
      ring
    refine ⟨fun role => (root : ℂ)⁻¹ * amounts turn weights (role, character),
      hweights 0, hweights 1, fun element => (hweights 2 element).trans ?_, ?_, ?_, fun role => ?_⟩
    · rw [← AddChar.map_neg_eq_conj]
      rfl
    · have h := settled.product
      rw [modeProduct] at h
      rw [← hsquare', eq_div_iff (pow_ne_zero 2 hroot')]
      push_cast at h
      field_simp
      linear_combination h
    · have h := settled.large
      nlinarith
    · have h := settled.balance role
      rw [norm_mul, norm_inv, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hroot, mul_pow,
        inv_pow]
      field_simp
      linear_combination h
  · rintro ⟨scale, carries⟩
    have hamounts : ∀ role other, amounts turn weights (role, other) =
        if character = other then (root : ℂ) * scale role else 0 := fun role other => by
      have h : amounts turn weights (role, other) = (root : ℂ)⁻¹ * (scale role *
          ∑ element, character (roleTurn turn role element) *
            conj (other (roleTurn turn role element))) := by
        rw [Finset.mul_sum]
        simp only [amounts]
        congr 1
        refine Finset.sum_congr rfl fun element _ => ?_
        rw [carries.eq_mul role element]
        ring
      rw [h, sum_place_mul_conj, ← hsquare']
      split_ifs
      · field_simp
      · simp
    refine ⟨fun role other hother => by rw [hamounts, ite_eq_right hother.symm], ?_, ?_,
      fun role => ?_⟩
    · simp only [modeProduct, hamounts, ↓reduceIte]
      have h := carries.product
      rw [← hsquare', eq_div_iff (pow_ne_zero 2 hroot')] at h
      push_cast
      linear_combination root * h
    · nlinarith [carries.large]
    · rw [hamounts, ite_eq_left rfl, norm_mul, Complex.norm_real, Real.norm_eq_abs,
        abs_of_pos hroot]
      linear_combination root ^ 2 * carries.balance role

end Transformer.TwoBases.SelfFound
