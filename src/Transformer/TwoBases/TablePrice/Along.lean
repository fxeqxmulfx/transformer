module

public import Transformer.TwoBases.TablePrice.Transform

/-!
# The part of a function along one character

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `Certificate.lean`.

* `along function character` is the part of a function along the conjugate of a character, `across`
  the rest. Their squares add up (`size_across_sq`).
* `transform_across`: the rest has the transforms of the function at all other characters.
* `IsBalanced extra`: the extra weights of the pairs sum to zero over the pairs with one `x`, over
  those with one `c`, and over those with one answer. Such weights give nothing to a unit two of
  whose functions are along one character (`weighedPairing_eq`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The part of a function along the conjugate of a character. -/
noncomputable def along (function : G → ℂ) (character : AddChar G ℂ) (x : G) : ℂ :=
  transform function character / Fintype.card G * conj (character x)

/-- What is left of a function without that part. -/
noncomputable def across (function : G → ℂ) (character : AddChar G ℂ) (x : G) : ℂ :=
  function x - along function character x

lemma along_add_across (function : G → ℂ) (character : AddChar G ℂ) :
    along function character + across function character = function :=
  funext fun x => add_sub_cancel (along function character x) (function x)

/-- The rest has nothing of the character and the same as the function of all others. -/
lemma transform_across [DecidableEq (AddChar G ℂ)] (function : G → ℂ)
    (character other : AddChar G ℂ) :
    transform (across function character) other =
      if other = character then 0 else transform function other := by
  have card_ne : (Fintype.card G : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have waves : ∑ x, conj (character x) * other x =
      if other = character then (Fintype.card G : ℂ) else 0 := by
    have h := AddChar.sum_eq_ite (other - character)
    rw [if_congr sub_eq_zero rfl rfl] at h
    rw [← h]
    refine sum_congr rfl fun x _ => ?_
    rw [AddChar.sub_apply, AddChar.map_neg_eq_conj, mul_comm]
  have split : transform (across function character) other = transform function other -
      transform function character / Fintype.card G * ∑ x, conj (character x) * other x := by
    simp only [transform, across, along, sub_mul, sum_sub_distrib, mul_sum, mul_assoc]
  rw [split, waves]
  split_ifs with same
  · rw [same, div_mul_cancel₀ _ card_ne, sub_self]
  · rw [mul_zero, sub_zero]

/-- **The squares of the two parts add up.** -/
lemma size_across_sq (function : G → ℂ) (character : AddChar G ℂ) :
    ‖transform function character‖ ^ 2 / Fintype.card G + size (across function character) ^ 2 =
      size function ^ 2 := by
  classical
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have rest := sum_norm_sq_transform (across function character)
  have whole := sum_norm_sq_transform function
  have term : ∀ other : AddChar G ℂ, ‖transform (across function character) other‖ ^ 2 =
      ‖transform function other‖ ^ 2 -
        if other = character then ‖transform function character‖ ^ 2 else 0 := fun other => by
    rw [transform_across]
    split_ifs with same
    · rw [same]
      simp
    · rw [sub_zero]
  simp only [term, sum_sub_distrib, sum_ite_eq', mem_univ, ite_true, whole] at rest
  field_simp
  linarith

lemma size_along (function : G → ℂ) (character : AddChar G ℂ) :
    size (along function character) =
      ‖transform function character‖ / √(Fintype.card G : ℝ) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have root := Real.mul_self_sqrt card_pos.le
  have root_pos : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr card_pos
  have term : ∀ x, ‖along function character x‖ ^ 2 =
      (‖transform function character‖ / Fintype.card G) ^ 2 := fun x => by
    rw [along, norm_mul, norm_div, Complex.norm_natCast, RCLike.norm_conj, AddChar.norm_apply,
      mul_one]
  rw [size, sum_congr rfl fun x _ => term x, sum_const, card_univ, nsmul_eq_mul,
    Real.sqrt_mul card_pos.le, Real.sqrt_sq (by positivity)]
  nth_rewrite 2 [← root]
  field_simp

/-- A function with nothing across a character is a multiple of its conjugate. -/
lemma eq_along_of_across {function : G → ℂ} {character : AddChar G ℂ}
    (none : size (across function character) = 0) (x : G) :
    function x = transform function character / Fintype.card G * conj (character x) := by
  have zero : across function character = 0 := by
    by_contra other
    exact size_ne_zero.mpr other none
  exact sub_eq_zero.mp (congrFun zero x)

/-- The extra weights sum to zero over the pairs with one `c`, with one `x` and with one answer. -/
def IsBalanced (extra : G × G → ℝ) : Prop :=
  (∀ c, ∑ x, extra (x, c) = 0) ∧ (∀ x, ∑ c, extra (x, c) = 0) ∧
    ∀ answer, ∑ x, extra (x, answer - x) = 0

/-- **Balanced extra weights give nothing to a unit two of whose functions are along one
character.** What is left has at least two functions across it. -/
lemma weighedPairing_eq {extra : G × G → ℝ} (balanced : IsBalanced extra)
    (character : AddChar G ℂ) (left right out : G → ℂ) :
    weighedPairing extra left right out =
      weighedPairing extra (across left character) (across right character) out +
      weighedPairing extra (along left character) (across right character)
        (across out (-character)) +
      weighedPairing extra (across left character) (along right character)
        (across out (-character)) := by
  have both : weighedPairing extra (along left character) (along right character) out = 0 := by
    rw [weighedPairing_eq_sum]
    refine sum_eq_zero fun answer _ => ?_
    have term : ∀ x, (extra (x, answer - x) : ℂ) *
        (along left character x * along right character (answer - x)) = extra (x, answer - x) *
          (transform left character / Fintype.card G * (transform right character /
            Fintype.card G) * conj (character answer)) := fun x => by
      have h : character answer = character x * character (answer - x) := by
        rw [← AddChar.map_add_eq_mul, add_sub_cancel]
      rw [along, along, h, map_mul]
      ring
    rw [sum_congr rfl fun x _ => term x, ← sum_mul, ← Complex.ofReal_sum, balanced.2.2 answer]
    simp
  have first : weighedPairing extra (along left character) (across right character)
      (along out (-character)) = 0 := by
    rw [weighedPairing, Fintype.sum_prod_type_right]
    refine sum_eq_zero fun c _ => ?_
    have term : ∀ x, (extra (x, c) : ℂ) * (along left character x * across right character c *
        along out (-character) (x + c)) = extra (x, c) * (transform left character /
          Fintype.card G * across right character c * (transform out (-character) /
            Fintype.card G) * character c) := fun x => by
      have one : conj (character x) * character x = 1 := by
        rw [Complex.conj_mul', AddChar.norm_apply, Complex.ofReal_one, one_pow]
      rw [along, along, AddChar.neg_apply, AddChar.map_neg_eq_conj, Complex.conj_conj,
        AddChar.map_add_eq_mul]
      linear_combination (extra (x, c) : ℂ) * (transform left character / Fintype.card G *
        across right character c * (transform out (-character) / Fintype.card G) *
          character c) * one
    rw [sum_congr rfl fun x _ => term x, ← sum_mul, ← Complex.ofReal_sum, balanced.1 c]
    simp
  have second : weighedPairing extra (across left character) (along right character)
      (along out (-character)) = 0 := by
    rw [weighedPairing, Fintype.sum_prod_type]
    refine sum_eq_zero fun x _ => ?_
    have term : ∀ c, (extra (x, c) : ℂ) * (across left character x * along right character c *
        along out (-character) (x + c)) = extra (x, c) * (across left character x *
          (transform right character / Fintype.card G) * (transform out (-character) /
            Fintype.card G) * character x) := fun c => by
      have one : conj (character c) * character c = 1 := by
        rw [Complex.conj_mul', AddChar.norm_apply, Complex.ofReal_one, one_pow]
      rw [along, along, AddChar.neg_apply, AddChar.map_neg_eq_conj, Complex.conj_conj,
        AddChar.map_add_eq_mul]
      linear_combination (extra (x, c) : ℂ) * (across left character x *
        (transform right character / Fintype.card G) * (transform out (-character) /
          Fintype.card G) * character x) * one
    rw [sum_congr rfl fun c _ => term c, ← sum_mul, ← Complex.ofReal_sum, balanced.2.1 x]
    simp
  have split : ∀ first' second' third first'' second'' third' : G → ℂ,
      weighedPairing extra (first' + first'') (second' + second'') (third + third') =
        weighedPairing extra first'' second'' (third + third') +
        weighedPairing extra first' second'' third' + weighedPairing extra first'' second' third' +
        weighedPairing extra first' second' (third + third') +
        weighedPairing extra first' second'' third + weighedPairing extra first'' second' third :=
    fun first' second' third first'' second'' third' => by
      simp only [weighedPairing, ← sum_add_distrib, Pi.add_apply]
      exact sum_congr rfl fun pair _ => by ring
  have h := split (along left character) (along right character) (along out (-character))
    (across left character) (across right character) (across out (-character))
  rw [along_add_across, along_add_across, along_add_across, both, first, second] at h
  rw [h]
  ring

end Transformer.TwoBases.TablePrice
