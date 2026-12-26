module

public import Transformer.TwoBases.SelfFound.BatchMean

/-!
# How far a loss rises along steps with drawn batches

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. This file is about any loss and any finite set from which the batches are drawn.

* `expect_exp_batch_le`: a step against the mean of a batch, with a rate `rate`, costs at most
  `-rate * ⟨slope, mean⟩ + bend / 2 * ‖rate • mean‖²`. The part of the noise that is `0` in the mean
  is paid by the fall of the loss, if the rate is small. So the mean of the exponential of the cost,
  times a number `sharp`, is at most that of `bend * rate ^ 2 * noise / count`, which is the noise
  of one window over the number of windows, times the bend.

The proof splits the cost into the part that is `0` in the mean and the part with the bend. The
first is a sum over the windows, so its exponential is a product, and `expect_prod_batch` has its
mean. `BatchLevel` puts such steps one after another.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped BigOperators

variable {name : Type*} [Fintype name] [Nonempty name] {E : Type*} [NormedAddCommGroup E]
  [InnerProductSpace ℝ E] {count : ℕ}

/-- The mean over a batch, for a slope `whole` and windows whose slopes differ from it by `gap`. -/
noncomputable def batchMeanOf (whole : E) (gap : name → E) (batch : Fin count → name) : E :=
  whole + (count : ℝ)⁻¹ • ∑ window, gap (batch window)

/-- **One step with a drawn batch**, in the mean of an exponential. The four conditions say that the
rate is small beside the bend, the noise, the largest gap of a window and `sharp`. -/
theorem expect_exp_batch_le {whole : E} {gap : name → E} 
    (balanced : ∀ direction, ∑ one, inner ℝ (gap one) direction = 0)
    (count_pos : 0 < count) {rate bend sharp noise reach : ℝ} (rate_nonneg : 0 ≤ rate)
    (bend_nonneg : 0 ≤ bend) (sharp_nonneg : 0 ≤ sharp) (gaps : ∀ one, ‖gap one‖ ≤ reach)
    (noisy : 𝔼 one, ‖gap one‖ ^ 2 ≤ noise) (short : rate * bend ≤ 1)
    (quiet : 4 * sharp * rate * noise ≤ count) (near : 2 * sharp * rate * ‖whole‖ * reach ≤ count)
    (low : sharp * bend * rate ^ 2 * reach ^ 2 ≤ 1) :
    𝔼 batch : Fin count → name, Real.exp (sharp * (-(rate * inner ℝ whole (batchMeanOf whole gap
      batch)) + bend * rate ^ 2 / 2 * ‖batchMeanOf whole gap batch‖ ^ 2)) ≤
        Real.exp (sharp * (bend * rate ^ 2 * noise / count)) := by
  have count_pos' : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  have reach_nonneg : 0 ≤ reach := (norm_nonneg _).trans (gaps (Classical.arbitrary name))
  have noise_nonneg : 0 ≤ noise := (expect_nonneg fun _ _ => by positivity).trans noisy
  set factor := 2 * sharp * rate * (1 - rate * bend) / count with factor_eq
  have slack : 0 ≤ 1 - rate * bend := by linarith
  have slack_le : 1 - rate * bend ≤ 1 := by linarith [mul_nonneg rate_nonneg bend_nonneg]
  have factor_nonneg : 0 ≤ factor := by positivity
  have factor_le : factor ≤ 2 * sharp * rate / count := by
    exact div_le_div_of_nonneg_right (mul_le_of_le_one_right (by positivity) slack_le) count_pos'.le
  let sum (batch : Fin count → name) : E := ∑ window, gap (batch window)
  -- The mean of the squared noise, and its largest value.
  have spread : 𝔼 batch : Fin count → name, ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2 ≤ noise / count := by
    simp only [norm_smul, mul_pow, ← mul_expect, sum, expect_norm_sq_sum balanced]
    rw [Real.norm_of_nonneg (by positivity)]
    calc _ = (𝔼 one, ‖gap one‖ ^ 2) / count := by field_simp
      _ ≤ _ := by gcongr
  have largest (batch : Fin count → name) : ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2 ≤ reach ^ 2 := by
    refine pow_le_pow_left₀ (norm_nonneg _) ?_ 2
    rw [norm_smul, Real.norm_of_nonneg (by positivity), inv_mul_le_iff₀ count_pos']
    exact (norm_sum_le_of_le univ fun window _ => gaps (batch window)).trans (by simp)
  -- The part that is `0` in the mean.
  have first : 𝔼 batch : Fin count → name,
      Real.exp (-(sharp * rate * ‖whole‖ ^ 2) - factor * inner ℝ whole (sum batch)) ≤ 1 := by
    have window : 𝔼 one, Real.exp (-(factor * inner ℝ whole (gap one))) ≤
        Real.exp (factor ^ 2 * ‖whole‖ ^ 2 * noise) := by
      refine (expect_exp_le ?_ fun one => ?_).trans (Real.exp_le_exp.mpr ?_)
      · rw [expect_neg_distrib, ← mul_expect, Fintype.expect_eq_sum_div_card,
          sum_congr rfl fun one _ => real_inner_comm (gap one) whole, balanced, zero_div, mul_zero,
          neg_zero]
      · rw [abs_neg, abs_mul, abs_of_nonneg factor_nonneg]
        calc _ ≤ 2 * sharp * rate / count * (‖whole‖ * reach) := by
              gcongr
              exact (abs_real_inner_le_norm _ _).trans (by gcongr; exact gaps one)
          _ = 2 * sharp * rate * ‖whole‖ * reach / count := by ring
          _ ≤ 1 := (div_le_one count_pos').mpr near
      · calc _ ≤ 𝔼 one, factor ^ 2 * ‖whole‖ ^ 2 * ‖gap one‖ ^ 2 := by
              refine expect_le_expect fun one _ => ?_
              rw [neg_sq, mul_pow, mul_assoc, ← mul_pow ‖whole‖]
              refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
              rw [← sq_abs]
              exact pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm _ _) 2
          _ ≤ _ := by
              rw [← mul_expect]
              gcongr
    calc _ = Real.exp (-(sharp * rate * ‖whole‖ ^ 2)) *
          𝔼 batch : Fin count → name,
            ∏ one, Real.exp (-(factor * inner ℝ whole (gap (batch one)))) := by
          rw [mul_expect]
          refine expect_congr rfl fun batch _ => ?_
          rw [← Real.exp_sum, ← Real.exp_add, inner_sum, mul_sum, sum_neg_distrib, sub_eq_add_neg]
      _ ≤ Real.exp (-(sharp * rate * ‖whole‖ ^ 2)) *
          Real.exp (factor ^ 2 * ‖whole‖ ^ 2 * noise) ^ count := by
          rw [expect_prod_batch fun one => Real.exp (-(factor * inner ℝ whole (gap one)))]
          gcongr
      _ ≤ 1 := by
          rw [← Real.exp_natCast_mul, ← Real.exp_add, Real.exp_le_one_iff]
          have square : count * factor ^ 2 * noise ≤ sharp * rate := by
            calc _ ≤ count * (2 * sharp * rate / count) ^ 2 * noise := by gcongr
              _ = sharp * rate * (4 * sharp * rate * noise / count) := by field_simp; ring
              _ ≤ sharp * rate * 1 := by
                  gcongr
                  exact (div_le_one count_pos').mpr quiet
              _ = _ := mul_one _
          nlinarith [mul_le_mul_of_nonneg_right square (sq_nonneg ‖whole‖)]
  -- The part with the bend.
  have second : 𝔼 batch : Fin count → name,
      Real.exp (sharp * bend * rate ^ 2 * ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2) ≤
        1 + 2 * (sharp * (bend * rate ^ 2 * noise / count)) := by
    have each (batch : Fin count → name) :
        Real.exp (sharp * bend * rate ^ 2 * ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2) ≤
          1 + 2 * (sharp * bend * rate ^ 2) * ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2 := by
      set amount := sharp * bend * rate ^ 2 * ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2 with amount_eq
      have amount_nonneg : 0 ≤ amount := by positivity
      have amount_le : amount ≤ 1 := by
        refine le_trans ?_ low
        rw [amount_eq]
        exact mul_le_mul_of_nonneg_left (largest batch) (by positivity)
      have := (abs_le.mp (Real.abs_exp_sub_one_sub_id_le
        (abs_le.mpr ⟨by linarith, amount_le⟩))).2
      nlinarith
    calc _ ≤ 𝔼 batch : Fin count → name,
          (1 + 2 * (sharp * bend * rate ^ 2) * ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2) :=
          expect_le_expect fun batch _ => each batch
      _ ≤ 1 + 2 * (sharp * bend * rate ^ 2) * (noise / count) := by
          rw [expect_add_distrib, Fintype.expect_const, ← mul_expect]
          gcongr
      _ = _ := by ring
  have split (batch : Fin count → name) : Real.exp (sharp * (-(rate * inner ℝ whole (batchMeanOf
      whole gap batch)) + bend * rate ^ 2 / 2 * ‖batchMeanOf whole gap batch‖ ^ 2)) ≤
        1 / 2 * Real.exp (-(sharp * rate * ‖whole‖ ^ 2) - factor * inner ℝ whole (sum batch)) +
          1 / 2 * Real.exp (sharp * bend * rate ^ 2 * ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2) := by
    set one := -(sharp * rate * ‖whole‖ ^ 2) - factor * inner ℝ whole (sum batch) with one_eq
    set two := sharp * bend * rate ^ 2 * ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2 with two_eq
    have exponent : sharp * (-(rate * inner ℝ whole (batchMeanOf whole gap batch)) +
        bend * rate ^ 2 / 2 * ‖batchMeanOf whole gap batch‖ ^ 2) ≤ one / 2 + two / 2 := by
      have cancel : factor * inner ℝ whole (sum batch) =
          2 * sharp * rate * (1 - rate * bend) * ((count : ℝ)⁻¹ * inner ℝ whole (sum batch)) := by
        rw [factor_eq]
        ring
      rw [one_eq, two_eq, cancel, batchMeanOf, norm_add_sq_real, inner_add_right,
        real_inner_self_eq_norm_sq, real_inner_smul_right]
      have : 0 ≤ sharp * rate * (1 - rate * bend) * ‖whole‖ ^ 2 := by positivity
      nlinarith
    refine (Real.exp_le_exp.mpr exponent).trans ?_
    rw [Real.exp_add, show one = one / 2 + one / 2 by ring, show two = two / 2 + two / 2 by ring,
      Real.exp_add (one / 2), Real.exp_add (two / 2)]
    ring_nf
    nlinarith [sq_nonneg (Real.exp (one * (1 / 2)) - Real.exp (two * (1 / 2)))]
  calc _ ≤ 𝔼 batch : Fin count → name, (1 / 2 * Real.exp (-(sharp * rate * ‖whole‖ ^ 2) -
        factor * inner ℝ whole (sum batch)) +
          1 / 2 * Real.exp (sharp * bend * rate ^ 2 * ‖(count : ℝ)⁻¹ • sum batch‖ ^ 2)) :=
        expect_le_expect fun batch _ => split batch
    _ ≤ 1 / 2 * 1 + 1 / 2 * (1 + 2 * (sharp * (bend * rate ^ 2 * noise / count))) := by
        rw [expect_add_distrib, ← mul_expect, ← mul_expect]
        gcongr
    _ = sharp * (bend * rate ^ 2 * noise / count) + 1 := by ring
    _ ≤ _ := Real.add_one_le_exp _

end Transformer.TwoBases.SelfFound
