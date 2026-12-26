module

public import Mathlib.Algebra.BigOperators.Expect
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Probability.UniformOn

/-!
# Means over a batch that is drawn with replacement

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself; `experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`: every window of a batch is
drawn from the same finite set, with replacement. So all batches `Fin count → name` are equally
likely, and `𝔼 batch, value batch` is the mean of a number over them.

* `lintegral_uniform`: this mean is the integral for the uniform law.
* `expect_prod_batch`: the mean of a product with one factor for each window is a power.
* `expect_norm_sq_sum`: when the windows are `0` in the mean, in every direction, the square of
  their sum is in the mean `count` times that of one window. So the mean over a batch has a
  `count`-th of the noise.
* `expect_exp_le`: the exponential of a small number that is `0` in the mean.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory ProbabilityTheory
open scoped BigOperators

/-- **The integral for the uniform law on a finite set is the mean.** -/
lemma lintegral_uniform {place : Type*} [Fintype place] [Nonempty place] [MeasurableSpace place]
    [MeasurableSingletonClass place] {value : place → ℝ} (nonneg : ∀ here, 0 ≤ value here) :
    ∫⁻ here, ENNReal.ofReal (value here) ∂uniformOn Set.univ =
      ENNReal.ofReal (𝔼 here, value here) := by
  have count_pos : (0 : ℝ) < Fintype.card place := Nat.cast_pos.mpr Fintype.card_pos
  rw [uniformOn, ProbabilityTheory.cond, Measure.restrict_univ, lintegral_smul_measure,
    lintegral_count, tsum_fintype, ← ENNReal.ofReal_sum_of_nonneg fun here _ => nonneg here,
    Fintype.expect_eq_sum_div_card, div_eq_inv_mul, ENNReal.ofReal_mul (inv_pos.mpr count_pos).le,
    ENNReal.ofReal_inv_of_pos count_pos, ENNReal.ofReal_natCast, smul_eq_mul]
  simp [Measure.count_univ]

variable {name : Type*} [Fintype name]

/-- **A product over the windows**: they are drawn independently, so its mean is a power. -/
lemma expect_prod_batch (factor : name → ℝ) (count : ℕ) :
    𝔼 batch : Fin count → name, ∏ window, factor (batch window) = (𝔼 one, factor one) ^ count := by
  rw [Finset.expect_pow, Fintype.piFinset_univ]

/-- A batch is its first window and the others. -/
lemma expect_batch_succ (value : {count : ℕ} → (Fin count → name) → ℝ) (count : ℕ) :
    𝔼 batch : Fin (count + 1) → name, value batch =
      𝔼 rest : Fin count → name, 𝔼 one, value (Fin.cons one rest : Fin (count + 1) → name) := by
  rw [Finset.expect_comm, ← Finset.expect_product', univ_product_univ]
  exact (Fintype.expect_equiv (Fin.consEquiv fun _ => name) _ _ fun _ => rfl).symm

variable [Nonempty name] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **The noise of a sum of windows**: the mean of the squares grows like the number of windows. -/
lemma expect_norm_sq_sum {gap : name → E} 
    (balanced : ∀ direction, ∑ one, inner ℝ (gap one) direction = 0) (count : ℕ) :
    𝔼 batch : Fin count → name, ‖∑ window, gap (batch window)‖ ^ 2 =
      count * 𝔼 one, ‖gap one‖ ^ 2 := by
  induction count with
  | zero => simp
  | succ count previous =>
    rw [expect_batch_succ fun batch => ‖∑ window, gap (batch window)‖ ^ 2]
    simp only [Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ]
    have each (rest : Fin count → name) : 𝔼 one, ‖gap one + ∑ window, gap (rest window)‖ ^ 2 =
        𝔼 one, ‖gap one‖ ^ 2 + ‖∑ window, gap (rest window)‖ ^ 2 := by
      have cross : 𝔼 one, inner ℝ (gap one) (∑ window, gap (rest window)) = 0 := by
        rw [Fintype.expect_eq_sum_div_card, balanced, zero_div]
      simp only [norm_add_sq_real, Finset.expect_add_distrib, ← Finset.mul_expect, cross, mul_zero,
        add_zero, Fintype.expect_const]
    simp only [each, Finset.expect_add_distrib, Fintype.expect_const, previous]
    push_cast
    ring

/-- **The exponential of a small number that is `0` in the mean** is in the mean at most the
exponential of the mean of its square. -/
lemma expect_exp_le {value : name → ℝ} (balanced : 𝔼 one, value one = 0)
    (small : ∀ one, |value one| ≤ 1) :
    𝔼 one, Real.exp (value one) ≤ Real.exp (𝔼 one, value one ^ 2) := by
  have each (one : name) : Real.exp (value one) ≤ 1 + value one + value one ^ 2 := by
    have := (abs_le.mp (Real.abs_exp_sub_one_sub_id_le (small one))).2
    linarith
  calc _ ≤ 𝔼 one, (1 + value one + value one ^ 2) := expect_le_expect fun one _ => each one
    _ = 𝔼 one, value one ^ 2 + 1 := by
        simp only [Finset.expect_add_distrib, Fintype.expect_const, balanced]
        ring
    _ ≤ _ := Real.add_one_le_exp _

/-- Two values, `1` and `-1`, drawn three times. -/
example : 𝔼 batch : Fin 3 → Bool, ‖∑ window, if batch window then (1 : ℝ) else -1‖ ^ 2 = 3 := by
  rw [expect_norm_sq_sum (gap := fun one : Bool => if one then (1 : ℝ) else -1) (by simp)]
  simp

example := expect_exp_le (value := fun one : Bool => if one then (1 / 2 : ℝ) else -1 / 2)
  (by rw [Fintype.expect_eq_sum_div_card, Fintype.sum_bool]; norm_num)
  (fun one => by cases one <;> norm_num [abs_le])

example := lintegral_uniform (place := Bool) (value := fun one => if one then 2 else 0)
  (fun one => by split_ifs <;> norm_num)

end Transformer.TwoBases.SelfFound
