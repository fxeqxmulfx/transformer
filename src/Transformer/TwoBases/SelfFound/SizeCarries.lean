module

public import Transformer.TwoBases.SelfFound.SizeDecay

/-!
# One character in one unit

Source: the question whether weight decay makes product units find their bases by themselves, for
one operation.

* `Carries` says that a unit is one given character.
* `carries_unique`: in a layer of least weight decay two units never carry the same character.
* `sum_conj_mul_unit`: what a unit contributes to the amplitude of a character.
* `eq_of_mean_cube`: three nonnegative numbers with the least sum for their product are equal.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] {k : Type*} {left right out : k → G → ℂ}

/-- Unit `j` is the character: `left` and `right` are multiples of it, `out` of its conjugate, and
none of the three is zero. -/
def Carries (left right out : k → G → ℂ) (j : k) (character : AddChar G ℂ) : Prop :=
  left j 0 ≠ 0 ∧ right j 0 ≠ 0 ∧ out j 0 ≠ 0 ∧ (∀ x, left j x = left j 0 * character x) ∧
    (∀ x, right j x = right j 0 * character x) ∧ ∀ x, out j x = out j 0 * conj (character x)

/-- Three numbers with the least sum for their product are equal. -/
lemma eq_of_mean_cube {x y z mean : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z) (hmean : 0 < mean)
    (product : x * y * z = mean ^ 3) (sum : x + y + z = 3 * mean) :
    x = mean ∧ y = mean ∧ z = mean := by
  have hgap : (x + y + z) * ((x - y) ^ 2 + (y - z) ^ 2 + (z - x) ^ 2) ≤ 0 := by
    have hidentity : (x + y + z) ^ 3 - 27 * (x * y * z) =
        (x + y + z) * ((x - y) ^ 2 + (y - z) ^ 2 + (z - x) ^ 2) / 2 +
          3 * (x * (y - z) ^ 2 + y * (z - x) ^ 2 + z * (x - y) ^ 2) := by ring
    rw [product, sum] at hidentity
    have hrest : 0 ≤ x * (y - z) ^ 2 + y * (z - x) ^ 2 + z * (x - y) ^ 2 := by positivity
    rw [sum]
    nlinarith
  have hsquares : (x - y) ^ 2 + (y - z) ^ 2 + (z - x) ^ 2 ≤ 0 :=
    nonpos_of_mul_nonpos_right hgap (by rw [sum]; positivity)
  have hxy : x - y = 0 := by nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (z - x)]
  have hyz : y - z = 0 := by nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (z - x)]
  exact ⟨by linarith, by linarith, by linarith⟩

example := eq_of_mean_cube (x := 1) (y := 1) (z := 1) (mean := 1) zero_le_one zero_le_one
  zero_le_one one_pos (by norm_num) (by norm_num)

variable [Fintype G]

omit [AddCommGroup G] in
/-- The size of a function of constant modulus. -/
lemma size_sq_of_norm {function : G → ℂ} {modulus : ℝ} (constant : ∀ x, ‖function x‖ = modulus) :
    size function ^ 2 = Fintype.card G * modulus ^ 2 := by
  simp only [size_sq, constant, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

example : size (1 : ZMod 5 → ℂ) ^ 2 = Fintype.card (ZMod 5) * 1 ^ 2 :=
  size_sq_of_norm fun _ => by simp

lemma Carries.norm_left {j : k} {character : AddChar G ℂ} (h : Carries left right out j character)
    (x : G) : ‖left j x‖ = ‖left j 0‖ := by
  rw [h.2.2.2.1 x, norm_mul, AddChar.norm_apply, mul_one]

lemma Carries.norm_right {j : k} {character : AddChar G ℂ} (h : Carries left right out j character)
    (x : G) : ‖right j x‖ = ‖right j 0‖ := by
  rw [h.2.2.2.2.1 x, norm_mul, AddChar.norm_apply, mul_one]

lemma Carries.norm_out {j : k} {character : AddChar G ℂ} (h : Carries left right out j character)
    (x : G) : ‖out j x‖ = ‖out j 0‖ := by
  rw [h.2.2.2.2.2 x, norm_mul, RCLike.norm_conj, AddChar.norm_apply, mul_one]

variable [DecidableEq G] [Fintype k]

/-- Two units of a layer of least weight decay never share a character. -/
lemma carries_unique (fits : FitsLabels left right out)
    (attained : weightDecay left right out = 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) {i j : k}
    {character : AddChar G ℂ} (hi : Carries left right out i character)
    (hj : Carries left right out j character) : i = j := by
  classical
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  obtain ⟨dual, hdual⟩ := ((volume_of_fits fits).2 (by
    rw [attained, rpow_four_thirds hcard, ← mul_assoc, mul_div_cancel_left₀ _ (by positivity),
      rpow_third_cube hcard.le])).2
  by_contra hne
  have hsame := congrFun (congrFun hdual i) i
  have hother := congrFun (congrFun hdual j) i
  simp only [Matrix.mul_apply, Matrix.of_apply, unitSizes, diagonal_apply_eq,
    diagonal_apply_ne _ (Ne.symm hne)] at hsame hother
  have hsum : ∀ {m : k}, Carries left right out m character → ∑ z, out m z * dual z i =
      out m 0 * ∑ z, conj (character z) * dual z i := fun hm => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun z _ => by rw [hm.2.2.2.2.2 z]; ring
  rw [hsum hi] at hsame
  rw [hsum hj] at hother
  rw [(mul_eq_zero.mp hother).resolve_left hj.2.2.1, mul_zero] at hsame
  have hleft : left i ≠ 0 := fun h => hi.1 (by rw [h]; rfl)
  exact size_ne_zero.mpr hleft (by exact_mod_cast hsame.symm)

omit [DecidableEq G] [Fintype k] in
/-- What a unit contributes to the amplitude of a character at the answer `0`. -/
lemma sum_conj_mul_unit (character : AddChar G ℂ) (j : k)
    (single : (left j = 0 ∧ right j = 0 ∧ out j = 0) ∨
      ∃ other, Carries left right out j other) :
    (Carries left right out j character →
      ∑ x, conj (character x) * (left j x * right j 0 * out j 0) =
        Fintype.card G * (left j 0 * right j 0 * out j 0)) ∧
    (¬ Carries left right out j character →
      ∑ x, conj (character x) * (left j x * right j 0 * out j 0) = 0) := by
  constructor
  · intro h
    have hterm : ∀ x, conj (character x) * (left j x * right j 0 * out j 0) =
        left j 0 * right j 0 * out j 0 := fun x => by
      have hunit : conj (character x) * character x = 1 := by
        rw [Complex.conj_mul', AddChar.norm_apply]
        norm_num
      rw [h.2.2.2.1 x]
      linear_combination left j 0 * right j 0 * out j 0 * hunit
    simp [hterm]
  · intro h
    rcases single with ⟨hleft, -, -⟩ | ⟨other, hother⟩
    · simp [hleft]
    · have hne : other - character ≠ 0 := fun heq => h (sub_eq_zero.mp heq ▸ hother)
      have hterm : ∀ x, conj (character x) * (left j x * right j 0 * out j 0) =
          (other - character) x * (left j 0 * right j 0 * out j 0) := fun x => by
        rw [hother.2.2.2.1 x, AddChar.sub_apply, AddChar.map_neg_eq_conj]
        ring
      simp only [hterm, ← Finset.sum_mul, AddChar.sum_eq_zero_iff_ne_zero.mpr hne, zero_mul]

end Transformer.TwoBases.SelfFound
