module

public import Transformer.TwoBases.SelfFound.SpeedBlindStart

/-!
# What the two blind layers write, after any number of steps

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main` from `scaledBlindStart`.

* `firstOutput_blind`: at every choice of rates and after every number of steps the first layer
  writes `zeroFeatures`, a multiple of one function at the numerator `0`, in all channels but the
  right one, `0`.
* `isUnpulled_second`: on these features the first unit of the second layer is blind too.
* `blindFirst_falls`: why `EnoughSteps` measures the crossing of a unit from the error without the
  unit. The first unit of `blindFirst` starts `96` above that error. Its error falls by `38.4` and
  more from where it starts, and it never gets below the error without it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter
open scoped ComplexConjugate Matrix
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97BlindSecond : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- What the first layer writes: a multiple of one function at the numerator `0`. -/
def zeroFeatures (scale : ℝ) (pair : Pair) (channel : ZMod 97) : ℂ :=
  (scale : ℂ) * (if pair.1 = 0 then oddPair pair.2 else 0) * offZero channel

/-- **The first layer writes the same wrong function**, times a real number, at every choice of
rates and after every number of steps. -/
theorem firstOutput_blind (scales : Fin 97 → ℝ × ℝ × ℝ) (number stop : Fin 97 → ℕ) :
    ∃ scale : ℝ, (IsGentle (1 / ((number 0 : ℝ) + 1)) 1 (faded (scales 0) (blindFirst 0)) →
      0 < scale ∧ scale ≤ 1) ∧ firstOutput (trainedOnData numeratorInput quotientLabels
        (descendFor number stop fun j => faded (scales j) (blindFirst j))) =
          zeroFeatures (scale * ((scales 0).1 * (scales 0).2.1 * (scales 0).2.2)) := by
  have other {j : Fin 97} (j_ne : j ≠ 0) : blindFirst j = (0, oddPair, Pi.single 0 1) :=
    ite_eq_right j_ne
  have place (candidate : ZMod 97) : (Pi.single 0 1 : ZMod 97 → ℂ) candidate =
      if candidate = 0 then 1 else 0 := by
    rw [Pi.single_apply]
  obtain ⟨scale, positive, sums⟩ := exists_sum_blind (width := 96) isUnpulled_first
    (fun j j_ne => by rw [other j_ne])
    (fun j j_ne => by
      rw [other j_ne, gather_numerator]
      exact pullLeft_quotient place)
    (fun j j_ne => by
      rw [other j_ne, gather_numerator]
      funext numerator
      simp [pullLeft, contribution, blindFirst, offZero, Pi.single_apply, apply_ite])
    scales number stop
  refine ⟨scale, positive, ?_⟩
  funext pair channel
  have own := congrFun (congrFun (congrFun sums pair.1) pair.2) channel
  simp only [Finset.sum_apply, contribution, numeratorInput, mul_ite, mul_one, mul_zero,
    sum_ite_eq', mem_univ, ite_true, Pi.smul_apply, smul_eq_mul] at own
  rw [firstOutput, own, zeroFeatures]
  simp only [blindFirst, ite_true, Pi.single_apply, ite_mul, one_mul, zero_mul, mul_assoc]

/-- **A fall of the error from the start of a run proves nothing.** The first unit of `blindFirst`
adds `96` to half the squared error of its layer. In its run this error falls by `2 / 5 * 96` and
more, as far as `EnoughSteps` asks. But the unit never crosses, for the error stays at or above the
error without the unit. -/
theorem blindFirst_falls {number : ℕ} (large : 9800 ≤ number) :
    let error := dataError numeratorInput quotientLabels
    let run := fun step => (dataDescend (1 / ((number : ℝ) + 1)) numeratorInput
      quotientLabels)^[step] (blindFirst 0)
    error (blindFirst 0) = error 0 + 96 ∧
      (∀ᶠ step in atTop, error (run step) + 2 / 5 * (1 * 96) ≤ error (blindFirst 0)) ∧
        ∀ step, error 0 ≤ error (run step) := by
  have sizes : roleSize (blindFirst 0) = ![1, 2, 96] := by
    have one : size (Pi.single 0 1 : ZMod 97 → ℂ) ^ 2 = 1 := (size_single_sq 0 1).trans (by simp)
    simp only [roleSize, blindFirst, ite_true, one, size_oddPair, size_offZero]
  have start := isUnpulled_first.dataError_eq
  rw [sizes] at start
  norm_num at start
  have cast : (9800 : ℝ) ≤ number := by exact_mod_cast large
  refine ⟨start, ?_, isUnpulled_first.error_zero_le _⟩
  have gentle : IsGentle (1 / ((number : ℝ) + 1)) 1 (blindFirst 0) := by
    refine ⟨by positivity, zero_le_one, ?_⟩
    rw [one_div_mul_eq_div, totalSize, sizes]
    refine div_le_one_of_le₀ ?_ (by positivity)
    norm_num [Fin.sum_univ_three]
    linarith
  filter_upwards [(isUnpulled_first.tends_error gentle (by positivity)).eventually_le_const
    (lt_add_one _)] with step le
  rw [start]
  linarith

example := blindFirst_falls (number := 9800) le_rfl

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

lemma isUnpulled_second :
    IsUnpulled (zeroFeatures scale) allLabels (192 * scale ^ 2) (blindSecond 0) where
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

end Second

end Transformer.TwoBases.SelfFound
