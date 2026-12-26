module

public import Transformer.TwoBases.TablePrice.RealClock
public import Transformer.TwoBases.TablePrice.RealRest

/-!
# The rows of pair weights, read by a character

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of
`PairWeightsLimit.lean`. Let each pair `(x, c)` have a weight, and let no unit with real weights get
more than `bound` times its sizes out of the pairs so weighed. The units of one character that read
`c` and write by its real or its imaginary part, with the best left factor for each, are four.

* `sum_row_sq_le`: together they bound the squares of the row sums and of what the rows give the
  double of the character.
* `exists_double_eq`: on a group of odd order each character is such a double.
* `eq_mean_of_sum_sq_le`: a real function whose squares are as small as its mean allows is constant.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

/-- Four real sums as the squares of two complex ones. -/
lemma sum_partOf_mul_sq {K : Type*} [Fintype K] (weight : K → ℝ) (first second : K → ℂ) :
    ∑ sides : Bool × Bool,
        (∑ k, weight k * (partOf sides.1 (first k) * partOf sides.2 (second k))) ^ 2 =
      (‖∑ k, weight k * (first k * conj (second k))‖ ^ 2 +
        ‖∑ k, weight k * (first k * second k)‖ ^ 2) / 2 := by
  simp only [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, Complex.re_sum, Complex.im_sum,
    Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero,
    add_zero, Complex.conj_re, Complex.conj_im, Fintype.sum_prod_type, Fintype.sum_bool, partOf,
    ite_true, Bool.false_eq_true, ite_false, mul_sub, mul_add, mul_neg, sum_sub_distrib,
    sum_add_distrib, sum_neg_distrib, sub_neg_eq_add]
  ring

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- On a group of odd order each character is the double of one. -/
lemma exists_double_eq (odd : Odd (Fintype.card G)) {character : AddChar G ℂ}
    (nontrivial : character ≠ 0) : ∃ half : AddChar G ℂ, half ≠ 0 ∧ half + half = character := by
  classical
  obtain ⟨number, card_eq⟩ := odd
  have none : (2 * number + 1) • character = 0 := by
    rw [← card_eq, ← AddChar.card_eq (α := G)]
    exact card_nsmul_eq_zero
  have double : (number + 1) • character + (number + 1) • character = character := by
    rw [← add_nsmul, show number + 1 + (number + 1) = 2 * number + 1 + 1 by ring, succ_nsmul, none,
      zero_add]
  exact ⟨_, fun zero => nontrivial (by rw [← double, zero, add_zero]), double⟩

omit [AddCommGroup G] in
/-- A real function with no spread is constant. -/
lemma eq_mean_of_sum_sq_le [Nonempty G] {function : G → ℝ}
    (tight : Fintype.card G * ∑ x, function x ^ 2 ≤ (∑ x, function x) ^ 2) (x : G) :
    function x = (∑ y, function y) / Fintype.card G := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have spread : Fintype.card G * ∑ y, (function y - (∑ z, function z) / Fintype.card G) ^ 2 =
      Fintype.card G * ∑ y, function y ^ 2 - (∑ y, function y) ^ 2 := by
    simp only [sub_sq, sum_add_distrib, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul,
      ← sum_mul, ← mul_sum]
    field_simp
    ring
  have none : ∑ y, (function y - (∑ z, function z) / Fintype.card G) ^ 2 = 0 :=
    le_antisymm (by nlinarith) (sum_nonneg fun _ _ => sq_nonneg _)
  exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp
    ((sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp none x (mem_univ x)))

variable {weight : G × G → ℝ} {bound : ℝ}

/-- What no real unit exceeds bounds the rows of the weights, read by a character. -/
lemma sum_row_sq_le (odd : Odd (Fintype.card G))
    (units : ∀ left right out : G → ℂ, (∀ x, (left x).im = 0) → (∀ x, (right x).im = 0) →
      (∀ x, (out x).im = 0) → (weighedPairing weight left right (centered out)).re ≤
        bound * (size left * size right * size out))
    {character : AddChar G ℂ} (nontrivial : character ≠ 0) :
    ∑ x, (∑ c, weight (x, c)) ^ 2 +
        ∑ x, ‖transform (fun c => (weight (x, c) : ℂ)) (character + character)‖ ^ 2 ≤
      2 * bound ^ 2 * Fintype.card G ^ 2 := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  set wave : Bool → G → ℂ := fun side x => ((partOf side (character x) : ℝ) : ℂ)
  set gain : Bool × Bool → G → ℝ := fun sides x =>
    ∑ c, weight (x, c) * (partOf sides.1 (character c) * partOf sides.2 (character (x + c)))
  have wave_sq : ∀ side, size (wave side) ^ 2 = (Fintype.card G : ℝ) / 2 := fun side => by
    rw [size_sq_eq_sum, ← sum_partOf_sq odd nontrivial side]
    exact sum_congr rfl fun x _ => by rw [Complex.norm_real, Real.norm_eq_abs, sq_abs]
  have wave_mean : ∀ side, centered (wave side) = wave side := fun side => by
    have none : ∑ x, wave side x = 0 := by
      have zero := (AddChar.sum_eq_zero_iff_ne_zero (ψ := character)).mpr nontrivial
      have real := congrArg (partOf side) zero
      have value : ∑ x, partOf side (character x) = 0 := by
        cases side <;> simpa [partOf] using real
      rw [← Complex.ofReal_sum, value, Complex.ofReal_zero]
    funext x
    rw [centered, none, zero_div, sub_zero]
  have each : ∀ sides, ∑ x, gain sides x ^ 2 ≤
      bound ^ 2 * (Fintype.card G / 2) ^ 2 := fun sides => by
    have value : (weighedPairing weight (fun x => (gain sides x : ℂ)) (wave sides.1)
        (centered (wave sides.2))).re = size (fun x => (gain sides x : ℂ)) ^ 2 := by
      rw [wave_mean, weighedPairing, Fintype.sum_prod_type, size_sq_eq_sum, Complex.re_sum]
      refine sum_congr rfl fun x _ => ?_
      rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, sq, mul_sum, Complex.re_sum]
      refine sum_congr rfl fun c _ => ?_
      rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, ← Complex.ofReal_mul, Complex.ofReal_re]
      ring
    have h := units (fun x => (gain sides x : ℂ)) (wave sides.1) (wave sides.2)
      (fun _ => Complex.ofReal_im _) (fun _ => Complex.ofReal_im _) fun _ => Complex.ofReal_im _
    rw [value] at h
    have gain_sq : size (fun x => (gain sides x : ℂ)) ^ 2 = ∑ x, gain sides x ^ 2 := by
      rw [size_sq_eq_sum]
      exact sum_congr rfl fun x _ => by rw [Complex.norm_real, Real.norm_eq_abs, sq_abs]
    rw [← gain_sq]
    rcases (zero_le_size fun x => (gain sides x : ℂ)).eq_or_lt with zero | positive
    · rw [← zero, zero_pow two_ne_zero]
      positivity
    · have less : size (fun x => (gain sides x : ℂ)) ≤
          bound * (size (wave sides.1) * size (wave sides.2)) := by
        refine le_of_mul_le_mul_left ?_ positive
        linarith
      refine (pow_le_pow_left₀ positive.le less 2).trans_eq ?_
      rw [mul_pow, mul_pow, wave_sq, wave_sq]
      ring
  have row : ∀ x, ∑ sides, gain sides x ^ 2 = ((∑ c, weight (x, c)) ^ 2 +
      ‖transform (fun c => (weight (x, c) : ℂ)) (character + character)‖ ^ 2) / 2 := fun x => by
    have same : ∀ c, character c * conj (character (x + c)) = conj (character x) := fun c => by
      rw [AddChar.map_add_eq_mul, map_mul, mul_left_comm, Complex.mul_conj,
        Complex.normSq_eq_norm_sq, AddChar.norm_apply]
      simp
    have twice : ∀ c, character c * character (x + c) =
        character x * (character + character) c := fun c => by
      rw [AddChar.map_add_eq_mul, AddChar.add_apply]
      ring
    rw [sum_partOf_mul_sq]
    congr 2
    · simp only [same]
      rw [← sum_mul, norm_mul, RCLike.norm_conj, AddChar.norm_apply, mul_one, ← Complex.ofReal_sum,
        Complex.norm_real, Real.norm_eq_abs, sq_abs]
    · simp only [twice, transform]
      rw [← one_mul ‖∑ c, (weight (x, c) : ℂ) * (character + character) c‖,
        ← AddChar.norm_apply character x, ← norm_mul, mul_sum]
      congr 2
      exact sum_congr rfl fun c _ => by ring
  have total := sum_le_sum fun (sides : Bool × Bool) (_ : sides ∈ univ) => each sides
  rw [Finset.sum_comm, sum_congr rfl fun x _ => row x, ← sum_div, sum_add_distrib, sum_const,
    card_univ, nsmul_eq_mul] at total
  norm_num at total
  linarith

end Transformer.TwoBases.TablePrice
