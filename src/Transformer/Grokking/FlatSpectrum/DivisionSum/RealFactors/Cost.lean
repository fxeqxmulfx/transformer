module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Form
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersBalance

/-!
# What the two real directions cost

Source: `review/flat_spectrum.md`, items WD13, WD17 and WD20, for the weights
`decay (|g| + ε)² / ε` of the second-order form; `AnswersBalance` for two complex factors. The
statements are not there.

The row of a summand pays for the two directions of `Form` the squared step times the cost of the
vector (`twoTurnCost_zero`). With the correction it pays at most twice that, and twice the largest
weight for each square of the row, times the square of what the row sends to the vector
(`twoTurnCost_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {width : Type*} [Fintype width]

/-- What a vector costs in a row with the given weights. -/
noncomputable def vectorCost (weight : width → Bool → ℝ) (vector : width → ℝ) : ℝ :=
  ∑ place, ‖(vector place : ℂ)‖ ^ 2 * ∑ part, weight place part

/-- Both steps along the vector pay the squared step times the cost of the vector. -/
lemma rowCost_two_steps (weight : width → Bool → ℝ) (vector : width → ℝ) (step : ℂ) :
    rowCost weight (fun place => step * vector place) +
        rowCost weight (fun place => step * star Complex.I * vector place) =
      ‖step‖ ^ 2 * vectorCost weight vector := by
  have turned := rowCost_add_rowCost_turn weight step fun place => (vector place : ℂ)
  simp only [star_mul', Complex.star_def, Complex.conj_ofReal, ← mul_assoc] at turned
  rw [vectorCost, ← turned]
  rfl

/-- Without the correction the row pays for the two steps alone. -/
lemma twoTurnCost_zero (weight : width → Bool → ℝ) (vector : width → ℝ) (row : width → ℂ)
    (left step : ℂ) :
    twoTurnCost weight vector row left step 0 = ‖step‖ ^ 2 * vectorCost weight vector := by
  rw [← rowCost_two_steps, twoTurnCost]
  simp only [realMix_apply, imaginaryMix_apply, neg_zero, zero_mul, Complex.ofReal_zero, add_zero]

/-- The part of a row that is orthogonal to a unit vector is not longer than the row. -/
lemma sum_norm_sq_sub_le (row : width → ℂ) {vector : width → ℝ}
    (length : ∑ place, vector place ^ 2 = 1) :
    ∑ place, ‖row place - (∑ other, row other * vector other) * vector place‖ ^ 2 ≤
      ∑ place, ‖row place‖ ^ 2 := by
  obtain ⟨first, first_eq⟩ : ∃ first, first = ∑ place, (row place).re * vector place := ⟨_, rfl⟩
  obtain ⟨second, second_eq⟩ : ∃ second, second = ∑ place, (row place).im * vector place := ⟨_, rfl⟩
  have sent : ∑ other, row other * (vector other : ℂ) = ⟨first, second⟩ := by
    apply Complex.ext <;> simp [first_eq, second_eq]
  have split (place : width) : ‖row place - (⟨first, second⟩ : ℂ) * vector place‖ ^ 2 =
      ‖row place‖ ^ 2 - 2 * first * ((row place).re * vector place) -
        2 * second * ((row place).im * vector place) + (first ^ 2 + second ^ 2) *
          vector place ^ 2 := by
    rw [Complex.sq_norm, Complex.sq_norm, Complex.normSq_apply, Complex.normSq_apply,
      Complex.sub_re, Complex.sub_im, Complex.re_mul_ofReal, Complex.im_mul_ofReal]
    ring
  simp only [sent, split, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, length,
    ← first_eq, ← second_eq]
  nlinarith [sq_nonneg first, sq_nonneg second]

/-- **With the correction** the row pays at most twice the steps, and twice the largest weight for
each square of the row times the square of what the row sends to the vector. -/
lemma twoTurnCost_le {weight : width → Bool → ℝ} {most : ℝ}
    (weight_nonneg : ∀ place part, 0 ≤ weight place part)
    (weight_le : ∀ place part, weight place part ≤ most) (most_nonneg : 0 ≤ most)
    {vector : width → ℝ} (length : ∑ place, vector place ^ 2 = 1) (row : width → ℂ) {left : ℂ}
    (left_unit : ‖left‖ = 1) (step : ℂ) :
    twoTurnCost weight vector row left step (-1) ≤ 2 * (‖step‖ ^ 2 * vectorCost weight vector) +
      ‖∑ other, row other * vector other‖ ^ 2 * (2 * most * ∑ place, ‖row place‖ ^ 2) := by
  set sent := ∑ other, row other * (vector other : ℂ)
  set rest : width → ℂ := fun place => row place - sent * vector place with rest_def
  have first := rowCost_add_le weight_nonneg (fun place => step * vector place)
    fun place => sent * (realMix left (-1) (rest place) : ℂ)
  have second := rowCost_add_le weight_nonneg (fun place => step * star Complex.I * vector place)
    fun place => sent * (imaginaryMix left (- -1) (rest place) : ℂ)
  have third := rowCost_mul_le weight_le sent fun place => (realMix left (-1) (rest place) : ℂ)
  have fourth := rowCost_mul_le weight_le sent fun place => (imaginaryMix left (- -1) (rest place) : ℂ)
  have steps := rowCost_two_steps weight vector step
  have squares : ∑ place, ‖(realMix left (-1) (rest place) : ℂ)‖ ^ 2 +
      ∑ place, ‖(imaginaryMix left (- -1) (rest place) : ℂ)‖ ^ 2 ≤ ∑ place, ‖row place‖ ^ 2 := by
    refine le_trans (le_of_eq ?_) (sum_norm_sq_sub_le row length)
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun place _ => ?_
    have turned : ‖star left * rest place‖ ^ 2 = ‖rest place‖ ^ 2 := by
      rw [norm_mul, norm_star, left_unit, one_mul]
    rw [Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs,
      realMix_apply, imaginaryMix_apply]
    change _ = ‖rest place‖ ^ 2
    rw [← turned, Complex.sq_norm, Complex.normSq_apply]
    ring
  have scaled := mul_le_mul_of_nonneg_left squares
    (mul_nonneg (mul_nonneg zero_le_two most_nonneg) (sq_nonneg ‖sent‖))
  simp only [mul_comm sent] at first second third fourth
  rw [twoTurnCost]
  change rowCost weight (fun place => step * vector place + realMix left (-1) (rest place) * sent) +
    rowCost weight (fun place => step * star Complex.I * vector place +
      imaginaryMix left (- -1) (rest place) * sent) ≤ _
  linarith

/-- Equal weights `1`, the vector `(0, 1)` and a row that is corrected. -/
example := twoTurnCost_le (weight := fun _ _ => 1) (fun _ _ => zero_le_one) (fun _ _ => le_rfl)
  zero_le_one (vector := ![0, 1]) (by simp) ![1, 2 * Complex.I] (left := Complex.I) (by simp) 3

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
