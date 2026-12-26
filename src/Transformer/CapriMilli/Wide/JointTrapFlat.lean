module

public import Transformer.CapriMilli.V3.ActivationTraining
public import Transformer.CapriMilli.Wide.JointTrapActivation
public import Transformer.CapriMilli.Wide.JointTrapRuns

/-!
# The loss of the full table near the zero weights, for every activation

Source: `experiments/capri_milli_mixed/src/model.rs`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`, on the full table and in real arithmetic;
`engine.rs`, the moments of its AdamW.

`Silent.meanLossWith_isLittleO`: near weights whose table and matrices are `0` the mean loss is
`log 97 + o(‖step‖²)`, for every analytic activation that is `0` at `0`. The proof uses that over
the full table every pair of a `c` and an answer occurs `96` times. On other sets of triples it is
false: `JointUneven` has the way down. `momentRun_scheduledAdamRun` says that a run of AdamW with a
schedule of rates has the moments that `JointMomentBasin` asks for. `JointTrapSilu` puts the two
together.
-/

@[expose] public section

open Asymptotics Filter Topology
open Transformer.Capri (Token)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (analyticAt_silu silu)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {activation : ℝ → ℝ}
  {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}

/-- **The loss of the full table near silent weights** is `log 97 + o(‖step‖²)`, for every analytic
activation that is `0` at `0`. -/
theorem Silent.meanLossWith_isLittleO (silent : Silent point)
    (smooth : ∀ value, AnalyticAt ℝ activation value) (zero : activation 0 = 0) :
    (fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      meanLossWith activation Finset.univ other - Real.log 97) =o[𝓝 point]
        fun other => ‖other - point‖ ^ 2 := by
  let change (other : EuclideanSpace ℝ (Coordinate (divisionShape shape))) (question : Question)
      (token : Token (divisionShape shape).toShape) : ℝ :=
    questionLogitsWith activation (WithLp.ofLp other) question token -
      questionLogits 1 (WithLp.ofLp other) question token
  have small (question : Question) (token : Token (divisionShape shape).toShape) :
      (fun other => change other question token) =o[𝓝 point] fun other => ‖other - point‖ ^ 2 :=
    ((silent.logitsWith_isLittleO smooth zero (questionTokens question) 2 token).sub
      (silent.logit_isLittleO 1 (questionTokens question) 2 token)).congr_left fun other =>
        sub_sub_sub_cancel_right _ _ _
  have total : (fun other => ∑ question : Question, 2 * ∑ token, |change other question token|)
      =o[𝓝 point] fun other => ‖other - point‖ ^ 2 :=
    IsLittleO.fun_sum fun question _ => (IsLittleO.fun_sum fun token _ =>
      (small question token).abs_left).const_mul_left 2
  have near : (fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      meanLossWith activation Finset.univ other - meanLoss 1 Finset.univ other) =o[𝓝 point]
        fun other => ‖other - point‖ ^ 2 := by
    refine (IsBigO.of_bound 1 (Eventually.of_forall fun other => ?_)).trans_isLittleO total
    have count : (1 : ℝ) ≤ (Finset.univ : Finset Question).card := by
      exact_mod_cast Finset.card_pos.2 (Finset.univ_nonempty (α := Question))
    rw [one_mul, Real.norm_eq_abs, Real.norm_eq_abs]
    refine le_trans ?_ (le_abs_self _)
    change |(∑ question, Landscape.Neural.crossEntropy _ _) / _ -
      (∑ question, Landscape.Neural.crossEntropy _ _) / _| ≤ _
    rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, abs_of_pos (one_pos.trans_le count)]
    refine (div_le_self (abs_nonneg _) count).trans ((Finset.abs_sum_le_sum_abs _ _).trans ?_)
    exact Finset.sum_le_sum fun question _ => abs_crossEntropy_sub_le_sum _ _ _
  exact (near.add (silent.meanLoss_isLittleO 1)).congr_left fun other => sub_add_sub_cancel _ _ _

/-- A run of AdamW with a schedule of rates keeps the moments that `MomentRun` asks for. -/
theorem momentRun_scheduledAdamRun {index : Type*} {decayed : index → Bool}
    {beta1 beta2 eps decay : ℝ} (beta2_nonneg : 0 ≤ beta2) (beta2_le : beta2 ≤ 1) (rates : ℕ → ℝ)
    (field : (index → ℝ) → index → ℝ) (start : index → ℝ) :
    MomentRun decayed beta1 beta2 eps decay field (fun step => rates (step + 1))
      (scheduledAdamRun rates (coordinateDecay decay decayed) beta1 beta2 eps (fun _ => field)
        start) where
  first_zero := rfl
  first_succ _ _ := rfl
  params_succ step coordinate := by
    rw [momentQuotient, ← Real.sqrt_div' _ (sub_nonneg.2 (pow_le_one₀ beta2_nonneg beta2_le))]
    rfl

/-! The witnesses: the zero weights, and a run on one decayed number with the field `x`. -/

example := (silent_zero (divisionShape trainedShape)).meanLossWith_isLittleO (shape := trainedShape)
  analyticAt_silu (by simp [silu])

example := momentRun_scheduledAdamRun (index := Fin 1) (decayed := fun _ => true) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1) (decay := 1) (by norm_num) (by norm_num) (fun _ => 1) id 1

end Transformer.CapriMilli.Wide
