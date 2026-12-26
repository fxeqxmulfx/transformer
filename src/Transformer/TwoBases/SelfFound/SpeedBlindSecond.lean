module

public import Transformer.TwoBases.SelfFound.SpeedBlindStart

/-!
# What the two blind layers write, after any number of steps

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main` from `blindStart`.

* `firstOutput_blind`: after every number of steps the first layer writes `zeroFeatures`, a positive
  multiple of one function at the numerator `0`, in all channels but the right one, `0`.
* `isBlind_second`: on these features the first unit of the second layer is blind too.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate Matrix
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97BlindSecond : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- What the first layer writes: a multiple of one function at the numerator `0`. -/
def zeroFeatures (scale : ℝ) (pair : Pair) (channel : ZMod 97) : ℂ :=
  (scale : ℂ) * (if pair.1 = 0 then oddPair pair.2 else 0) * offZero channel

/-- **After every number of steps the first layer writes the same wrong function**, times a positive
number. -/
theorem firstOutput_blind {number : Fin 97 → ℕ} (large : 192 ≤ number 0) (stop : Fin 97 → ℕ) :
    ∃ scale : ℝ, 0 < scale ∧ scale ≤ 1 ∧
      firstOutput (trainedOnData numeratorInput quotientLabels
        (descendFor number stop blindFirst)) = zeroFeatures scale := by
  have cast : (192 : ℝ) ≤ number 0 := by exact_mod_cast large
  have right : size (blindFirst 0).2.1 ^ 2 = 2 := size_oddPair
  have out : size (blindFirst 0).2.2 ^ 2 = 96 := size_offZero
  have left : size (readThrough numeratorInput (blindFirst 0).1) ^ 2 = 1 := by
    rw [readThrough_numerator]
    exact (size_single_sq 0 1).trans (by simp)
  have other {j : Fin 97} (j_ne : j ≠ 0) : blindFirst j = (0, oddPair, Pi.single 0 1) :=
    ite_eq_right j_ne
  have place (candidate : ZMod 97) : (Pi.single 0 1 : ZMod 97 → ℂ) candidate =
      if candidate = 0 then 1 else 0 := by
    rw [Pi.single_apply]
  obtain ⟨scale, positive, le, sums⟩ := exists_sum_blind (width := 96) (start := blindFirst)
    (number := number) (stop := stop) isBlind_first (fun j j_ne => by rw [other j_ne])
    (fun j j_ne => by
      rw [other j_ne, gather_numerator]
      exact pullLeft_quotient place)
    (fun j j_ne => by
      rw [other j_ne, gather_numerator]
      funext numerator
      simp [pullLeft, contribution, blindFirst, offZero, Pi.single_apply, apply_ite])
    (by rw [right, out]; linarith) (by rw [left, out]; linarith) (by rw [left, right]; linarith)
  refine ⟨scale, positive, le, ?_⟩
  funext pair channel
  have own := congrFun (congrFun (congrFun sums pair.1) pair.2) channel
  simp only [Finset.sum_apply, contribution, numeratorInput, mul_ite, mul_one, mul_zero,
    sum_ite_eq', mem_univ, ite_true, Pi.smul_apply, smul_eq_mul] at own
  rw [firstOutput, own, zeroFeatures]
  simp only [blindFirst, ite_true, Pi.single_apply, ite_mul, one_mul, zero_mul, mul_assoc]

example := firstOutput_blind (number := fun _ => 192) le_rfl fun _ => 1000

section Second

variable {scale : ℝ}

/-- The part of `zeroFeatures` that depends on the pair. -/
def column (scale : ℝ) (pair : Pair) : ℂ := (scale : ℂ) * if pair.1 = 0 then oddPair pair.2 else 0

lemma conj_column (pair : Pair) : conj (column scale pair) = column scale pair := by
  unfold column
  split_ifs <;> simp [conj_oddPair]

/-- **What does not depend on the denominator at the numerator `0` cancels.** -/
lemma sum_column_mul {value : Pair → ℂ} {same : ℂ}
    (constant : ∀ denominator, value (0, denominator) = same) :
    ∑ pair, column scale pair * value pair = 0 := by
  rw [Fintype.sum_prod_type, sum_eq_single 0 (fun numerator _ other => by simp [column, other])
    (by simp)]
  simp only [column, ite_true, constant, mul_assoc]
  rw [← mul_sum, sum_oddPair_mul, mul_zero]

lemma sum_column_sq : ∑ pair, column scale pair * column scale pair = 2 * (scale : ℂ) ^ 2 := by
  rw [Fintype.sum_prod_type, sum_eq_single 0 (fun numerator _ other => by simp [column, other])
    (by simp)]
  have split (denominator : (ZMod 97)ˣ) : column scale (0, denominator) *
      column scale (0, denominator) =
        (scale : ℂ) ^ 2 * (oddPair denominator * oddPair denominator) := by
    simp only [column, ite_true]
    ring
  rw [sum_congr rfl fun denominator _ => split denominator, ← mul_sum, sum_oddPair_sq, mul_comm]

lemma readThrough_zeroFeatures :
    readThrough (zeroFeatures scale) offZero = fun pair => 96 * column scale pair := by
  funext pair
  rw [readThrough, ← sum_offZero_sq, sum_mul]
  exact sum_congr rfl fun _ _ => by rw [zeroFeatures, column]; ring

lemma gather_zeroFeatures (values : Pair → ℂ) : gather (zeroFeatures scale) values =
    fun channel => offZero channel * ∑ pair, column scale pair * values pair := by
  funext channel
  rw [gather, mul_sum]
  refine sum_congr rfl fun pair _ => ?_
  rw [show zeroFeatures scale pair channel = column scale pair * offZero channel from rfl, map_mul,
    conj_column, conj_offZero]
  ring

/-- The labels at the numerator `0` pull no first function. -/
lemma gather_pullLeft_labels (right out : ZMod 97 → ℂ) :
    gather (zeroFeatures scale) (pullLeft allLabels right out) = 0 := by
  rw [gather_zeroFeatures]
  funext channel
  rw [sum_column_mul (same := pullLeft allLabels right out (0, 1)) fun denominator => by
    simp only [pullLeft, allLabels, quotient_at_zero], mul_zero]
  rfl

lemma isBlind_second :
    IsBlind (zeroFeatures scale) allLabels (192 * scale ^ 2) (blindSecond 0) where
  gram_nonneg := by positivity
  own := by
    change gather _ (readThrough _ offZero) = _ • offZero
    rw [readThrough_zeroFeatures, gather_zeroFeatures]
    funext channel
    have split (pair : Pair) : column scale pair * (96 * column scale pair) =
        96 * (column scale pair * column scale pair) := by ring
    rw [sum_congr rfl fun pair _ => split pair, ← mul_sum, sum_column_sq, Pi.smul_apply,
      smul_eq_mul]
    push_cast
    ring
  left := gather_pullLeft_labels _ _
  right := by
    change pullRight allLabels (readThrough _ offZero) _ = 0
    rw [readThrough_zeroFeatures]
    funext summand
    have split (pair : Pair) : ∑ candidate, allLabels pair summand candidate *
        (conj (96 * column scale pair) * conj ((blindSecond 0).2.2 candidate)) =
          column scale pair * (96 * ∑ candidate, allLabels pair summand candidate *
            conj ((blindSecond 0).2.2 candidate)) := by
      rw [map_mul, conj_column, Complex.conj_ofNat, mul_sum, mul_sum]
      exact sum_congr rfl fun _ _ => by ring
    rw [pullRight, sum_congr rfl fun pair _ => split pair]
    exact sum_column_mul (same := 96 * ∑ candidate, allLabels (0, 1) summand candidate *
      conj ((blindSecond 0).2.2 candidate)) fun denominator => by
        simp only [allLabels, quotient_at_zero]
  out := by
    change pullAnswer allLabels (readThrough _ offZero) _ = 0
    rw [readThrough_zeroFeatures]
    funext candidate
    have split (pair : Pair) : ∑ summand, allLabels pair summand candidate *
        (conj (96 * column scale pair) * conj ((blindSecond 0).2.1 summand)) =
          column scale pair * (96 * ∑ summand, allLabels pair summand candidate *
            conj ((blindSecond 0).2.1 summand)) := by
      rw [map_mul, conj_column, Complex.conj_ofNat, mul_sum, mul_sum]
      exact sum_congr rfl fun _ _ => by ring
    rw [pullAnswer, sum_congr rfl fun pair _ => split pair]
    exact sum_column_mul (same := 96 * ∑ summand, allLabels (0, 1) summand candidate *
      conj ((blindSecond 0).2.1 summand)) fun denominator => by
        simp only [allLabels, quotient_at_zero]

lemma size_readThrough_second (le : scale ≤ 1) (nonneg : 0 ≤ scale) :
    size (readThrough (zeroFeatures scale) (blindSecond 0).1) ^ 2 ≤ 18432 := by
  change size (readThrough (zeroFeatures scale) offZero) ^ 2 ≤ 18432
  have h := star_dotProduct_self (readThrough (zeroFeatures scale) offZero)
  have split (pair : Pair) : star (readThrough (zeroFeatures scale) offZero) pair *
      readThrough (zeroFeatures scale) offZero pair =
        9216 * (column scale pair * column scale pair) := by
    rw [readThrough_zeroFeatures, Pi.star_apply, RCLike.star_def, map_mul, conj_column,
      Complex.conj_ofNat]
    ring
  rw [dotProduct, sum_congr rfl fun pair _ => split pair, ← mul_sum, sum_column_sq] at h
  have value : size (readThrough (zeroFeatures scale) offZero) ^ 2 = 18432 * scale ^ 2 := by
    have h' : (((9216 * (2 * scale ^ 2) : ℝ)) : ℂ) =
        ((size (readThrough (zeroFeatures scale) offZero) ^ 2 : ℝ) : ℂ) := by
      rw [← h]
      push_cast
      ring
    linarith [Complex.ofReal_injective h']
  rw [value]
  nlinarith [pow_le_one₀ nonneg le (n := 2)]

end Second

end Transformer.TwoBases.SelfFound
