module

public import Transformer.TwoBases.HiddenPairs.Defs
public import Transformer.TwoBases.HiddenPairs.Share
public import Transformer.TwoBases.SelfFound.SizeQuotientWaves

/-!
# Taking one wave out of a unit

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units. The facts here are the Fourier transform of a finite abelian group.

* `waveSum`: the amount of a character in a function, `∑ f(x) χ(x)`.
* `without`: the function without its part along the conjugate of `χ`. This takes away
  `|waveSum|² / |G|` of its squared size (`size_sq_without`).
* `meeting_without`: `meeting left right z` is the sum of the products `left x · right (z - x)`.
  Taking the wave out of both functions takes it out of their meeting, and nothing else, because the
  amounts multiply (`waveSum_meeting`).
* `exists_common_wave`: if the meeting is more than half as large as it can be, one wave holds more
  than half of both functions.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The amount of a character in a function. -/
def waveSum (function : G → ℂ) (character : AddChar G ℂ) : ℂ := ∑ x, function x * character x

/-- The function without its part along the conjugate of the character. -/
noncomputable def without (function : G → ℂ) (character : AddChar G ℂ) (x : G) : ℂ :=
  function x - waveSum function character / Fintype.card G * conj (character x)

lemma card_complex_ne_zero : (Fintype.card G : ℂ) ≠ 0 :=
  Nat.cast_ne_zero.mpr Fintype.card_ne_zero

omit [Fintype G] in
lemma conj_mul_character [Finite G] (character : AddChar G ℂ) (x : G) :
    conj (character x) * character x = 1 := by
  rw [Complex.conj_mul', AddChar.norm_apply]
  norm_num

omit [Fintype G] in
lemma conj_character_sub [Finite G] (character : AddChar G ℂ) (z x : G) :
    conj (character (z - x)) = conj (character z) * character x := by
  rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj, map_mul, Complex.conj_conj]

/-- **Taking a wave out** takes `|waveSum|² / |G|` of the squared size. -/
theorem size_sq_without (function : G → ℂ) (character : AddChar G ℂ) :
    size (without function character) ^ 2 =
      size function ^ 2 - ‖waveSum function character‖ ^ 2 / Fintype.card G := by
  have card_ne := card_complex_ne_zero (G := G)
  have complex : ((size (without function character) ^ 2 : ℝ) : ℂ) =
      ((size function ^ 2 - ‖waveSum function character‖ ^ 2 / Fintype.card G : ℝ) : ℂ) := by
    rw [size_sq_eq_sum, size_sq_eq_sum]
    push_cast
    simp only [← Complex.mul_conj']
    set amount := waveSum function character with amount_eq
    have term (x : G) : without function character x * conj (without function character x) =
        function x * conj (function x) -
          conj amount / Fintype.card G * (function x * character x) -
          amount / Fintype.card G * conj (function x * character x) +
          amount * conj amount / Fintype.card G ^ 2 := by
      have one := conj_mul_character character x
      simp only [without, map_sub, map_mul, map_div₀, Complex.conj_conj, Complex.conj_natCast,
        ← amount_eq]
      linear_combination amount * conj amount / Fintype.card G ^ 2 * one
    simp only [term, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← map_sum, sum_const, card_univ,
      nsmul_eq_mul]
    change _ - _ * waveSum function character - _ * conj (waveSum function character) + _ = _
    rw [← amount_eq]
    field_simp
    ring
  exact_mod_cast complex

/-- The amounts of a wave in two functions multiply to its amount in their meeting. -/
theorem waveSum_meeting (left right : G → ℂ) (character : AddChar G ℂ) :
    waveSum (meeting left right) character =
      waveSum left character * waveSum right character := by
  simp only [waveSum, meeting, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  rw [mul_sum, ← Equiv.sum_comp (Equiv.addRight x)]
  refine sum_congr rfl fun y _ => ?_
  simp only [Equiv.coe_addRight, add_sub_cancel_right, AddChar.map_add_eq_mul]
  ring

/-- **The meeting without a wave** is the meeting of the two functions without it. -/
theorem meeting_without (left right : G → ℂ) (character : AddChar G ℂ) (z : G) :
    meeting (without left character) (without right character) z =
      without (meeting left right) character z := by
  have card_ne := card_complex_ne_zero (G := G)
  have term (x : G) : without left character x * without right character (z - x) =
      left x * right (z - x) -
        waveSum right character / Fintype.card G * conj (character z) * (left x * character x) -
        waveSum left character / Fintype.card G * conj (character z) *
          (right (z - x) * character (z - x)) +
        waveSum left character * waveSum right character / Fintype.card G ^ 2 *
          conj (character z) := by
    have one := conj_mul_character character x
    have other : conj (character x) = conj (character z) * character (z - x) := by
      have := conj_character_sub character z (z - x)
      rwa [sub_sub_cancel] at this
    have both : conj (character x) * conj (character (z - x)) = conj (character z) := by
      rw [conj_character_sub]
      linear_combination conj (character z) * one
    simp only [without]
    linear_combination (-(waveSum left character / Fintype.card G * right (z - x))) * other -
      waveSum right character / Fintype.card G * left x * conj_character_sub character z x +
      waveSum left character * waveSum right character / Fintype.card G ^ 2 * both
  have shifted : ∑ x, right (z - x) * character (z - x) = waveSum right character :=
    Equiv.sum_comp (Equiv.subLeft z) fun x => right x * character x
  have direct : ∑ x, left x * character x = waveSum left character := rfl
  rw [without, waveSum_meeting]
  simp only [meeting, term, sum_add_distrib, sum_sub_distrib, ← mul_sum, shifted, direct,
    sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- Cauchy–Schwarz for the amount of a wave. -/
theorem norm_waveSum_le (function : G → ℂ) (character : AddChar G ℂ) :
    ‖waveSum function character‖ ≤ √(Fintype.card G) * size function := by
  have bound := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ
    (fun x => star (character x)) function
  simp only [star_star, norm_star, AddChar.norm_apply, one_pow, sum_const, card_univ,
    nsmul_eq_mul, mul_one] at bound
  rwa [show waveSum function character = ∑ x, character x * function x from
    sum_congr rfl fun x _ => mul_comm _ _]

/-- **A large meeting has one wave in common**: more than half of each function is on it. -/
theorem exists_common_wave {left right : G → ℂ}
    (large : Fintype.card G * (size left ^ 2 * size right ^ 2) < 2 * size (meeting left right) ^ 2) :
    ∃ character : AddChar G ℂ,
      size left ^ 2 < 2 * (‖waveSum left character‖ ^ 2 / Fintype.card G) ∧
      size right ^ 2 < 2 * (‖waveSum right character‖ ^ 2 / Fintype.card G) := by
  classical
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have total (function : G → ℂ) :
      ∑ character : AddChar G ℂ, ‖waveSum function character‖ ^ 2 / Fintype.card G =
        size function ^ 2 := by
    rw [← sum_div]
    simp only [waveSum]
    rw [sum_norm_sq_character_sum, mul_div_cancel_left₀ _ card_pos.ne']
  have product : ∑ character : AddChar G ℂ, ‖waveSum left character‖ ^ 2 / Fintype.card G *
      (‖waveSum right character‖ ^ 2 / Fintype.card G) =
        size (meeting left right) ^ 2 / Fintype.card G := by
    rw [← total, sum_div]
    refine sum_congr rfl fun character _ => ?_
    rw [waveSum_meeting, norm_mul]
    ring
  obtain ⟨character, first, second⟩ := exists_common_large
    (first := fun character : AddChar G ℂ => ‖waveSum left character‖ ^ 2 / Fintype.card G)
    (second := fun character => ‖waveSum right character‖ ^ 2 / Fintype.card G)
    (fun _ => by positivity) (fun _ => by positivity) (by
      rw [product, total, total, ← mul_div_assoc, lt_div_iff₀ card_pos]
      linarith)
  rw [total] at first second
  exact ⟨character, first, second⟩

example := exists_common_wave (G := ZMod 5) (left := 1) (right := 1) (by
  simp only [size_sq_eq_sum, meeting]
  norm_num [ZMod.card])

end Transformer.TwoBases.HiddenPairs
