module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersUnits
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Model

/-!
# The runs of full-batch AdamW on the real model end at second-order limits

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss);
`adamW_converges_to_second_order` for the convergence; `AdamWideRun` for two complex factors. The
statements are not there.

* `lossField_div`: the gradient of a loss divided by a number. With `adamRun_div_params` the mean
  over `count` questions is the sum with `count · ε` in the place of `ε`.
* `exists_rateBound_of_real_second_order`: below a bound on the rate almost every start of a box
  has a run that converges to weights with the properties `RealLimit` and `RealCurved`. What these
  two imply for the answers is the matter of `Answers`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

/-- The gradient field of a loss divided by a number. -/
theorem lossField_div {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
    (smooth : Differentiable ℝ loss) (count : ℝ) :
    lossField (fun point => loss point / count) =
      fun point place => lossField loss point place / count := by
  funext point place
  have scaled : HasGradientAt (fun point => loss point / count)
      (count⁻¹ • gradient loss (WithLp.toLp 2 point)) (WithLp.toLp 2 point) := by
    rw [hasGradientAt_iff_hasFDerivAt]
    refine (((smooth (WithLp.toLp 2 point)).hasGradientAt.hasFDerivAt).const_mul
      count⁻¹).congr_fderiv ?_ |>.congr_of_eventuallyEq (Eventually.of_forall fun nearby => ?_)
    · ext direction
      simp
    · simp only [div_eq_inv_mul]
  rw [lossField, scaled.gradient, lossField, PiLp.smul_apply, smul_eq_mul, div_eq_inv_mul]

example := lossField_div (fun point => (analyticAt_product_loss point).differentiableAt) 2

variable {summand pair width : Type*} [Fintype summand] [Fintype pair] [Fintype width]
  {seen : Set (summand × pair)} {table : Matrix summand pair ℂ} {count eps decay margin : ℝ}

/-- **The runs on the mean loss of the real model end at second-order limits.** Let all weights with
`RealLimit` at `count · ε` and `RealCurved` with some positive `margin` have a property. Then for all
`0 ≤ β₁, β₂ < 1`, every warmup and every box of starts with `decay · size < 1` there is a bound on the
rate, and at every constant rate below it (after the warmup) almost every start of the box has a run
of full-batch AdamW that converges to weights with this property. The bound is chosen after all the
rest and is not computed. -/
theorem exists_rateBound_of_real_second_order (count_pos : 0 < count) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (margin_pos : 0 < margin)
    {property : (RealPlace summand pair width → ℝ) → Prop}
    (holds : ∀ weights, RealLimit seen table (count * eps) decay (readoutOf weights) (codeOf weights) →
      RealCurved seen table (count * eps) decay margin (readoutOf weights) (codeOf weights) →
        property weights)
    {beta1 beta2 : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (warmup : ℕ) {size : ℝ} (size_lt : decay * size < 1) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : RealPlace summand pair width → ℝ, (∀ place, |start place| ≤ size) →
        ∃ limit : RealPlace summand pair width → ℝ,
          Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
            (fun _ => lossField fun weights => realPairLoss seen table weights / count)
              start step).params) atTop (𝓝 limit) ∧ property limit := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := adamW_converges_to_second_order
    (analyticAt_realPairLoss (width := width) seen table) warmup beta1_nonneg beta1_lt beta2_nonneg
      beta2_lt (mul_pos count_pos eps_pos) decay_pos size_lt margin_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start run_converges start_le
  obtain ⟨limit, tends, balance, curved⟩ := run_converges start_le
  rw [lossField_div (fun point => (analyticAt_realPairLoss seen table point).differentiableAt)]
  simp only [adamRun_div_params ⟨rate, warmup, beta1, beta2, eps, decay⟩ count_pos
    (fun _ => lossField (realPairLoss seen table)) start]
  exact ⟨limit, tends, holds limit (realLimit_of_balance balance) (realCurved_of_curvature curved)⟩

/-- **Weights with the two properties exist** for every table, every set of seen questions, every width
and all positive constants: a run of AdamW ends at them. -/
theorem exists_real_second_order_limit (seen : Set (summand × pair)) (table : Matrix summand pair ℂ)
    (width : Type*) [Fintype width] (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (margin_pos : 0 < margin) : ∃ weights : RealPlace summand pair width → ℝ,
      RealLimit seen table eps decay (readoutOf weights) (codeOf weights) ∧
        RealCurved seen table eps decay margin (readoutOf weights) (codeOf weights) := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_rateBound_of_real_second_order (seen := seen)
    (table := table) (width := width) (count := 1) one_pos eps_pos decay_pos margin_pos
      (fun weights limit curved => And.intro limit curved) (beta1 := 0) (beta2 := 0) le_rfl one_pos
        le_rfl one_pos 0 (size := 1 / (2 * decay)) (by field_simp; norm_num)
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between rateBound_pos
  obtain ⟨start, near, run⟩ := (Measure.dense_of_ae
    (converges rate rate_pos rate_lt)).inter_open_nonempty (Metric.ball 0 (1 / (2 * decay)))
      Metric.isOpen_ball ⟨0, Metric.mem_ball_self (by positivity)⟩
  obtain ⟨limit, -, properties⟩ := run fun place =>
    (norm_le_pi_norm start place).trans (mem_ball_zero_iff.1 near).le
  rw [one_mul] at properties
  exact ⟨limit, properties⟩

/-- One summand, two pairs, the number `1` for both, `ε = 1`, decay `1` and the width `3`. -/
example := exists_real_second_order_limit (Set.univ : Set (Fin 1 × Fin 2)) (of fun _ _ => 1) (Fin 3)
  (eps := 1) (decay := 1) (margin := 1) one_pos one_pos one_pos

/-- The rates for these constants, with the moment decays and the warmup of openai/grok. -/
example := exists_rateBound_of_real_second_order (seen := (Set.univ : Set (Fin 1 × Fin 2)))
  (table := of fun _ _ => 1) (width := Fin 3) (count := 2) (eps := 1) (decay := 1) (margin := 1)
  two_pos one_pos one_pos one_pos (fun _ limit curved => And.intro limit curved)
  (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num) (by norm_num) (by norm_num) 10
  (size := 1 / 2) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
