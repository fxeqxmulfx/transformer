module

public import Transformer.CapriMilli.Wide.JointTrapFlat
public import Transformer.CapriMilli.Wide.JointTrapProgram
public import Transformer.CapriMilli.Wide.JointTrapSize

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

**This is no explanation of the standstill of the seeds**, for three reasons.

* The starts of the trap have a probability of at most `10⁻⁴⁰⁵⁶³²`, which is part of the theorem.
  The proof gives far fewer. Its set is a ball around the zero weights with the radius of
  `exists_moment_basin`, which each update of warmup makes smaller by the factor
  `3 + 1 / ((1 - β₁) ε decay)`, about `10¹¹` at these constants. After `4410` of them it is below
  `10⁻⁴⁸⁵⁰⁰`. So that there is a trap for every warmup says nothing about warmups in practice.
* The trap needs the full table, over which the products of two rows of the table cancel. On the
  seen halves of the seeds, and on the full table without the triples of one hidden pair, no ball
  around the zero weights is a trap for all small rates (`JointUnevenPairs`).
* The seeds do not stand still near the zero weights. In the weight files of ten runs of the same
  recipe the decayed numbers have the norm `56` at the start and `358` to `370` at the update
  `10000`, where the runs still answer about `2 / 97` of the triples.
-/

@[expose] public section

open Filter Topology MeasureTheory
open Transformer.Capri (Token)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (analyticAt_silu silu)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {activation : ℝ → ℝ}

/-- **The program's AdamW fails with positive probability, at every width and for every analytic
activation that is `0` at `0`**, if it sees the full table at each update. At every peak rate up to
`1 / decay` the runs from an open set of starts converge to weights at which every logit is `0`, and
no weight moves further than `tolerance` from the center of the set. The set depends on the warmup,
and the one of the proof shrinks by a large factor with each update of it. -/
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

/-- **The network and the constants of the ten seeds, on the full table: training fails with a
positive probability, which is at most `10⁻⁴⁰⁵⁶³²` for the starts found here.** SiLU, `trainedShape`
with `405664` weights, `β₁ = 0.9`, `β₂ = 0.98`, `ε = 10⁻⁸`, the rate `0.01` after a warmup of `4410`
updates, the decay `0.01` and the program's initialization. The seeds saw drawn windows of half of
the triples, so they are not covered; see `JointUnevenPairs` for their halves. -/
theorem silu_fails_with_positive_probability : ∃ starts : Set (Weights trainedShape),
    IsOpen starts ∧ 0 < initialLaw decays (programVariance trainedShape)
      (undecayedStart trainedShape) starts ∧ initialLaw decays (programVariance trainedShape)
        (undecayedStart trainedShape) starts ≤ (1 / 10) ^ 405632 ∧ ∀ start ∈ starts,
          ∃ limit : Weights trainedShape, Tendsto (fun step =>
            (scheduledAdamRun (programRate (1 / 100) 4410) (coordinateDecay (1 / 100) decays)
              (9 / 10) (49 / 50) (1 / 10 ^ 8)
                (fun _ => programFieldWith (shape := trainedShape) silu Finset.univ) start
                  step).params) atTop (𝓝 limit) ∧
            ∀ question : Question,
              questionLogitsWith (shape := trainedShape) silu limit question = 0 ∧
                ¬ LargestLogitWith (shape := trainedShape) silu limit question := by
  obtain ⟨starts, isOpen, positive, fails⟩ := activation_fails_with_positive_probability
    (shape := trainedShape) (activation := silu) (beta1 := 9 / 10) (beta2 := 49 / 50)
    (eps := 1 / 10 ^ 8) (decay := 1 / 100) (tolerance := 1 / 100) analyticAt_silu (by simp [silu])
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) 4410 (variance := programVariance trainedShape)
    (fun coordinate _ => programVariance_pos (by decide) coordinate)
  have each (start : Weights trainedShape) (member : start ∈ starts) :=
    fails (1 / 100) (by norm_num) (by norm_num) start member
  exact ⟨starts, isOpen, positive, (measure_mono fun start member => (each start member).1 0).trans
    initialLaw_near_silent_le, fun start member => (each start member).2⟩

/-! The theorem for every activation is applied in `silu_fails_with_positive_probability`. -/

end Transformer.CapriMilli.Wide
