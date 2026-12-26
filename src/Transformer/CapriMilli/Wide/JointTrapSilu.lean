module

public import Transformer.CapriMilli.V3.ActivationTraining
public import Transformer.CapriMilli.Wide.JointTrapActivation
public import Transformer.CapriMilli.Wide.JointTrapProgram
public import Transformer.CapriMilli.Wide.TrainingLaw

/-!
# The trap of the program's AdamW, for SiLU

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, `wsd`, `finish_backward` and `adamw`; in
real arithmetic, without the cooldown and with the full table at each update.

`program_fails_with_positive_probability` (`JointTrapProgram.lean`) is for the bounded SiLU of
Capri-Milli v3, which those ten seeds do not have. Here is the same for every activation that is
analytic and `0` at `0` (`activation_fails_with_positive_probability`), so for SiLU
(`silu_fails_with_positive_probability`, at the shape and the constants of the seeds: rate `0.01`,
decay `0.01`, a warmup of `4410` updates). From an open set of starts of positive probability the
run converges to weights at which every logit is `0` and no question is answered.

What this does not say. The updates of the seeds see 2048 windows drawn from half of the triples,
and the proof uses that over the full table the products of two rows of the table cancel; so it is
no statement about the seeds. The set of starts is not computed, and nothing says that it is likely:
all ten seeds left the standstill.
-/

@[expose] public section

open Asymptotics Filter Topology MeasureTheory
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

/-- **The program's AdamW fails with positive probability, at every width and for every analytic
activation that is `0` at `0`**, if it sees the full table at each update. At every peak rate up to
`1 / decay` the runs from an open set of starts converge to weights at which every logit is `0`, and
no weight moves further than `tolerance` from the center of the set. -/
theorem activation_fails_with_positive_probability
    (smooth : ∀ value, AnalyticAt ℝ activation value) (zero : activation 0 = 0)
    {beta1 beta2 eps decay tolerance : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_le : beta2 ≤ 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (tolerance_pos : 0 < tolerance) (warmup : ℕ)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ start ∈ starts,
        let path : ℕ → Weights (divisionShape shape) := fun step =>
          (scheduledAdamRun (programRate rate warmup) (coordinateDecay decay decays) beta1 beta2 eps
            (fun _ => programFieldWith activation Finset.univ) start step).params
        (∀ step coordinate, |path step coordinate -
          silentStart (divisionShape shape) coordinate| < tolerance) ∧
          ∃ limit : Weights (divisionShape shape), Tendsto path atTop (𝓝 limit) ∧
            ∀ question : Question, questionLogitsWith activation limit question = 0 ∧
              ¬ LargestLogitWith activation limit question := by
  have analytic := analyticAt_meanLossWith (shape := shape) smooth Finset.univ
  have twice : ContDiff ℝ 2 (meanLossWith (shape := shape) activation Finset.univ) :=
    AnalyticOnNhd.contDiff fun other _ => analytic other
  have flat (other : EuclideanSpace ℝ (Coordinate (divisionShape shape)))
      (none : decayedPart decays other = 0) := hessian_eq_zero_of_isLittleO twice
        (Silent.meanLossWith_isLittleO ((decayedPart_eq_zero_iff other).1 none) smooth zero)
  have center_zero : decayedPart decays (silentStart (divisionShape shape)) = 0 :=
    (decayedPart_eq_zero_iff _).2 (silent_silentStart _)
  obtain ⟨radius, radius_pos, basin⟩ := exists_moment_basin (beta2 := beta2) twice
    (fun other none => (flat other none).1) center_zero (flat _ center_zero).2 beta1_nonneg beta1_lt
    eps_pos decay_pos warmup tolerance_pos (field := programFieldWith activation Finset.univ)
    fun other => by
      refine (norm_le_of_abs_le zero_le_one fun coordinate => ?_).trans_eq (one_mul _)
      change |offsetDamping _ coordinate *
        gradient (meanLossWith activation Finset.univ) other coordinate| ≤ _
      rw [abs_mul, abs_of_pos (offsetDamping_pos _ _)]
      exact mul_le_mul_of_nonneg_right (offsetDamping_le_one _ _) (abs_nonneg _)
  have continuous : Continuous fun start : Weights (divisionShape shape) =>
      (WithLp.toLp 2 start : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :=
    PiLp.continuous_toLp 2 _
  refine ⟨(fun start => WithLp.toLp 2 start) ⁻¹' Metric.ball (silentStart (divisionShape shape))
    radius, Metric.isOpen_ball.preimage continuous, ?_, fun rate rate_pos small start member => ?_⟩
  · refine initialLaw_pos_of_mem_nhds decays variance_pos
      (witness := WithLp.ofLp (silentStart (divisionShape shape)))
      (fun coordinate free => ite_eq_right free) ?_
    exact continuous.continuousAt.preimage_mem_nhds (Metric.ball_mem_nhds _ radius_pos)
  · obtain ⟨stays, limit, none, converges⟩ := basin rate rate_pos small _
      (fun step => programRate_nonneg rate_pos.le warmup (step + 1))
      (fun step => programRate_le rate_pos.le warmup (step + 1))
      (fun step late => ite_eq_right (not_lt.2 (late.trans (Nat.le_succ step)))) _
      (momentRun_scheduledAdamRun beta2_nonneg beta2_le _ _ start) member
    have silent := (decayedPart_eq_zero_iff limit).1 none
    have logits_zero (question : Question) :
        questionLogitsWith activation (WithLp.ofLp limit) question = 0 := by
      funext token
      have row (other : Token (divisionShape shape).toShape) :
          tableRow (WithLp.ofLp limit) other = 0 := Silent.tableRow_eq silent other
      simp [questionLogitsWith, logitsWith, Landscape.Neural.tiedReadout, row]
    refine ⟨fun step coordinate => ?_, WithLp.ofLp limit,
      ((PiLp.continuous_ofLp 2 _).tendsto limit).comp converges, fun question =>
        ⟨logits_zero question, fun right => ?_⟩⟩
    · exact (PiLp.norm_apply_le (WithLp.toLp 2 _ - silentStart (divisionShape shape))
        coordinate).trans_lt (mem_ball_iff_norm.1 (stays step))
    · obtain ⟨token, wrong⟩ : ∃ token : Token (divisionShape shape).toShape,
          token ≠ residueToken (answer question) :=
        ⟨residueToken (answer question + 1), fun same =>
          absurd (residueToken_injective same) (by simp [show (1 : ZMod 97) ≠ 0 by decide])⟩
      have less := right token wrong
      rw [logits_zero question] at less
      exact lt_irrefl _ less

/-- **The network and the constants of the ten seeds, on the full table: training fails with
positive probability.** SiLU, `trainedShape` with `405664` weights, `β₁ = 0.9`, `β₂ = 0.98`,
`ε = 10⁻⁸`, the rate `0.01` after a warmup of `4410` updates, the decay `0.01` and the program's
initialization. The seeds saw drawn windows of half of the triples, so they are not covered. -/
theorem silu_fails_with_positive_probability : ∃ starts : Set (Weights trainedShape),
    IsOpen starts ∧ 0 < initialLaw decays (programVariance trainedShape)
      (undecayedStart trainedShape) starts ∧ ∀ start ∈ starts,
        ∃ limit : Weights trainedShape, Tendsto (fun step =>
          (scheduledAdamRun (programRate (1 / 100) 4410) (coordinateDecay (1 / 100) decays) (9 / 10)
            (49 / 50) (1 / 10 ^ 8) (fun _ => programFieldWith (shape := trainedShape) silu
              Finset.univ) start step).params) atTop (𝓝 limit) ∧
          ∀ question : Question,
            questionLogitsWith (shape := trainedShape) silu limit question = 0 ∧
              ¬ LargestLogitWith (shape := trainedShape) silu limit question := by
  obtain ⟨starts, isOpen, positive, fails⟩ := activation_fails_with_positive_probability
    (shape := trainedShape) (activation := silu) (beta1 := 9 / 10) (beta2 := 49 / 50)
    (eps := 1 / 10 ^ 8) (decay := 1 / 100) (tolerance := 1) analyticAt_silu (by simp [silu])
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos 4410
    (variance := programVariance trainedShape)
    (fun coordinate _ => programVariance_pos (by decide) coordinate)
  exact ⟨starts, isOpen, positive, fun start member =>
    (fails (1 / 100) (by norm_num) (by norm_num) start member).2⟩

/-! The witnesses: the zero weights, and a run on one decayed number with the field `x`. The theorem
for every activation is applied in `silu_fails_with_positive_probability`. -/

example := (silent_zero (divisionShape trainedShape)).meanLossWith_isLittleO (shape := trainedShape)
  analyticAt_silu (by simp [silu])

example := momentRun_scheduledAdamRun (index := Fin 1) (decayed := fun _ => true) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1) (decay := 1) (by norm_num) (by norm_num) (fun _ => 1) id 1

end Transformer.CapriMilli.Wide
