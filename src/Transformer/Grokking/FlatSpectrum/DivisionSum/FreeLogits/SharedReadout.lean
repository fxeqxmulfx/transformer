module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Flat
public import Transformer.Grokking.FlatSpectrum.Training.Logits

/-!
# In a sum of three-fold products the empty network is a trap at every width

Source: the cross-entropy over the `97` residues that the programs of `experiments/capri_milli_v3`
are trained with, and their one readout for all questions; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`. The model and the statements are not there.

The simplest model with a shared readout has three numbers in a unit: one for each pair, one for each
summand and one for each candidate. The logit is the sum over the units of the three-fold products
(`sharedLogit`), and the loss is the mean cross-entropy of the seen questions (`sharedLoss`). Near the
zero weights every logit is of the third order, so the loss is flat to the second order
(`sharedLoss_isLittleO`), while the penalty of AdamW is not. So at every width, for every set of seen
questions and all `ε, decay > 0`,

* the empty network is a second-order limit, with a positive form in every direction, and it
  answers nothing (`empty_network_is_second_order`);
* a ball of starts runs into it, at every rate up to `1 / decay`
  (`exists_ball_run_to_empty_network`).

So the second-order points of this model do not all answer the seen questions, and
`adamW_converges_to_second_order` alone cannot show that training ends at right answers. What would
have to be shown is that the starts of the programs are not in such a basin.

What this does not say.

* How large the ball is: the proof gives a very small one. The curvature of the trap is `ε decay`, `10⁻¹⁰` at
  the recorded `ε` and the decay `0.01`, and comes from the decay alone. In a numerical search at the
  modulus `7` and the widths `4`, `5`, `6` and `8`, by L-BFGS on the penalized loss and not by AdamW, all
  starts of the size `10⁻⁶` ended at the empty network and none from `10⁻⁵` on. Of these, two of `256` at
  the width `4` ended at other points with a wrong answer, and none of `768` at the larger widths
  (`experiments/capri_milli_convergence/tracks/real-factors.md`).
* That the programs have this trap: their networks are not sums of three-fold products. Nor is it a
  statement about shared readouts in general: this model also has a third factor.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Asymptotics Filter Topology
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Geometry (probability probability_pos sum_probability)
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (crossEntropy analyticAt_crossEntropy)

variable {pair summand candidate width : Type*} [Fintype candidate] [Fintype width]

/-- The weights: in every unit one for each pair, each summand and each candidate. -/
abbrev SharedPlace (pair summand candidate width : Type*) := (pair ⊕ summand ⊕ candidate) × width

/-- The logit of a candidate: the products of the three numbers of a unit, summed over the units. -/
def sharedLogit (weights : SharedPlace pair summand candidate width → ℝ) (question : pair × summand)
    (option : candidate) : ℝ :=
  ∑ unit, weights (.inl question.1, unit) * weights (.inr (.inl question.2), unit) *
    weights (.inr (.inr option), unit)

/-- **The mean cross-entropy of the seen questions.** -/
noncomputable def sharedLoss [Fintype pair] [Fintype summand] (seen : Finset (pair × summand))
    (label : pair × summand → candidate)
    (weights : EuclideanSpace ℝ (SharedPlace pair summand candidate width)) : ℝ :=
  (∑ question ∈ seen, crossEntropy (sharedLogit (WithLp.ofLp weights) question) (label question)) /
    seen.card

variable [Fintype pair] [Fintype summand] {seen : Finset (pair × summand)}
  {label : pair × summand → candidate}

theorem analyticAt_sharedLoss
    (weights : EuclideanSpace ℝ (SharedPlace pair summand candidate width)) :
    AnalyticAt ℝ (sharedLoss seen label) weights := by
  have entry (place : SharedPlace pair summand candidate width) : AnalyticAt ℝ
      (fun point : EuclideanSpace ℝ (SharedPlace pair summand candidate width) => point place)
        weights :=
    (EuclideanSpace.proj place :
      EuclideanSpace ℝ (SharedPlace pair summand candidate width) →L[ℝ] ℝ).analyticAt weights
  exact (Finset.analyticAt_fun_sum _ fun question _ => analyticAt_crossEntropy (fun option =>
    Finset.analyticAt_fun_sum _ fun unit _ => ((entry _).fun_mul (entry _)).fun_mul (entry _))
      _).div_const

/-- A logit is of the third order in the weights. -/
lemma abs_sharedLogit_le (weights : EuclideanSpace ℝ (SharedPlace pair summand candidate width))
    (question : pair × summand) (option : candidate) :
    |sharedLogit (WithLp.ofLp weights) question option| ≤ Fintype.card width * ‖weights‖ ^ 3 := by
  have entry (place : SharedPlace pair summand candidate width) : |weights place| ≤ ‖weights‖ :=
    PiLp.norm_apply_le weights place
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun unit _ =>
    (?_ : _ ≤ ‖weights‖ ^ 3)).trans_eq (by simp))
  rw [abs_mul, abs_mul, pow_succ, sq]
  exact mul_le_mul (mul_le_mul (entry _) (entry _) (abs_nonneg _) (norm_nonneg _)) (entry _)
    (abs_nonneg _) (by positivity)

omit [Fintype pair] [Fintype summand] in
/-- Near equal logits the cross-entropy is `log |candidates|` up to twice the largest logit and half
its square. -/
lemma abs_crossEntropy_sub_log_le (logits : candidate → ℝ) (target : candidate) {size : ℝ}
    (small : ∀ option, |logits option| ≤ size) :
    |crossEntropy logits target - Real.log (Fintype.card candidate)| ≤ 2 * size + size ^ 2 / 2 := by
  have lower := crossEntropy_first_order (fun _ => 0) logits target
  have upper := crossEntropy_le_add (fun _ => 0) logits target (r := size) (by simpa using small)
  rw [crossEntropy_zero] at lower upper
  simp only [sub_zero] at lower upper
  have mean : |∑ option, probability (fun _ => 0) option * logits option| ≤ size := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    refine (Finset.sum_le_sum fun option _ => (?_ : _ ≤ probability (fun _ => 0) option * size)).trans
      ?_
    · rw [abs_mul, abs_of_pos (probability_pos _ _)]
      exact mul_le_mul_of_nonneg_left (small option) (probability_pos _ _).le
    · rw [← Finset.sum_mul, sum_probability _ target, one_mul]
  have own := abs_le.1 (small target)
  have mean' := abs_le.1 mean
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg size]

/-- **The loss is flat to the second order at the zero weights.** -/
theorem sharedLoss_isLittleO :
    (fun weights : EuclideanSpace ℝ (SharedPlace pair summand candidate width) =>
      sharedLoss seen label weights - sharedLoss seen label
        (0 : EuclideanSpace ℝ (SharedPlace pair summand candidate width))) =o[𝓝 0]
          fun weights => ‖weights‖ ^ 2 := by
  have third (question : pair × summand) :
      (fun weights : EuclideanSpace ℝ (SharedPlace pair summand candidate width) =>
        crossEntropy (sharedLogit (WithLp.ofLp weights) question) (label question) -
          Real.log (Fintype.card candidate)) =o[𝓝 0] fun weights => ‖weights‖ ^ 2 := by
    have cubic : (fun weights : EuclideanSpace ℝ (SharedPlace pair summand candidate width) =>
        crossEntropy (sharedLogit (WithLp.ofLp weights) question) (label question) -
          Real.log (Fintype.card candidate)) =O[𝓝 0] fun weights => ‖weights‖ ^ 3 := by
      refine IsBigO.of_bound (2 * Fintype.card width + (Fintype.card width : ℝ) ^ 2 / 2) ?_
      filter_upwards [Metric.ball_mem_nhds
        (0 : EuclideanSpace ℝ (SharedPlace pair summand candidate width)) one_pos] with weights near
      have bound := abs_crossEntropy_sub_log_le
        (sharedLogit (WithLp.ofLp weights) question) (label question) fun option =>
        abs_sharedLogit_le weights question option
      have small : ‖weights‖ ^ 3 ≤ 1 := pow_le_one₀ (norm_nonneg _) (mem_ball_zero_iff.1 near).le
      rw [Real.norm_eq_abs, Real.norm_of_nonneg (by positivity)]
      refine bound.trans ?_
      have := mul_le_mul_of_nonneg_left small
        (by positivity : 0 ≤ (Fintype.card width : ℝ) ^ 2 / 2 * ‖weights‖ ^ 3)
      nlinarith
    refine cubic.trans_isLittleO ?_
    have powers := (isLittleO_pow_pow (𝕜 := ℝ) (by norm_num : 2 < 3)).comp_tendsto
      (tendsto_norm_zero (E := EuclideanSpace ℝ (SharedPlace pair summand candidate width)))
    exact powers
  have total := (IsLittleO.sum fun question (_ : question ∈ seen) => third question).const_mul_left
    (seen.card : ℝ)⁻¹
  refine total.congr_left fun weights => ?_
  have start (question : pair × summand) : crossEntropy (sharedLogit (WithLp.ofLp
      (0 : EuclideanSpace ℝ (SharedPlace pair summand candidate width))) question) (label question) =
        Real.log (Fintype.card candidate) := by
    have zero : sharedLogit (WithLp.ofLp
        (0 : EuclideanSpace ℝ (SharedPlace pair summand candidate width))) question =
          fun _ => 0 := by
      funext option
      simp [sharedLogit]
    rw [zero, crossEntropy_zero]
  simp only [sharedLoss, start, Finset.sum_apply, Finset.sum_sub_distrib]
  ring

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
