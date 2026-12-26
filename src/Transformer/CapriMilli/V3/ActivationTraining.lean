module

public import Transformer.CapriMilli.V3.Activation
public import Transformer.CapriMilli.V3.Convergence
public import Transformer.CapriMilli.V3.StaysSchedule

/-!
# Training with SiLU: convergence, and the right answers that it keeps

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `finish_backward` and `adamw`, whose update
that trainer repeats. The arithmetic is real, and every update sees all seen triples.

`Convergence` and `StaysRight` speak of the bounded SiLU, which those ten seeds do not have. Here
both are proved for every activation that is analytic on the line, so for SiLU (`silu`), and for
every schedule of rates in `[0, rateBound]`:

* `activationRun_converges`: an offset or a gain reaches `bound`, or all the numbers of the network
  converge, if the rates stay away from `0` in the end;
* `activationRun_keeps_right`: once the energy is below `log 2 / N`, all `N` seen triples stay right
  for as long as no offset and no gain passes `bound`.

The ten seeds do not meet the condition of the second. `log 2 / N` is `1.53 · 10⁻⁶` for their
`N = 451632` seen triples. In their files from the update `50000` on, and in those of 32 other runs
of the recipe from `5000` on, `ε` times the penalty of the decay alone is `1.5` to `6.6` times
that. After the last update of the ten seeds all seen triples are right, and yet the mean loss
alone is above it for seven of them. So this theorem says nothing of these runs, whose answers do
not stay right before the cooldown (`StaysHalf`). `StaysWrong` bounds the number of wrong triples,
`StaysWhile` has a weaker condition, which three of the ten meet after the last update, and
`StaysZeros` a case with `9312` triples in which the condition here holds. A run with the decay
`0.1`, drawn batches and the rate `0.003` meets it and later has wrong answers.

What is not here. `rateBound` is positive and not computed, so the rate `0.01` of the seeds is not
covered; their updates see 2048 drawn windows; nothing says that a run reaches an energy below
`log 2 / N`; nothing is said of triples that are not seen, so neither of the held-out triples nor
of the hidden pairs. The theorems on starts that end right (`ExistsTraining`, `RightAnswers`) are
for the bounded SiLU only; one on starts that fail with SiLU is in `Wide.JointTrapSilu`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol.AdamConvergence
open Landscape.Neural (analyticAt_silu silu)

variable {shape : Shape} {activation : ℝ → ℝ} {beta1 beta2 eps decay startRadius weight : ℝ}

/-- `finish_backward` on the full batch, for a network with this activation. -/
noncomputable def programFieldWith (activation : ℝ → ℝ) (seen : Finset Question) :
    Weights (divisionShape shape) → Weights (divisionShape shape) :=
  dampedField (meanLossWith activation seen) fun point =>
    offsetDamping (WithLp.ofLp (gradient (meanLossWith activation seen) point))

theorem programFieldWith_boundedSilu (activationBound : ℝ) (seen : Finset Question) :
    programFieldWith (shape := shape) (boundedSilu activationBound) seen =
      programField activationBound seen := rfl

/-- A triple is answered right: a strictly largest logit at `a / b + c`. -/
def LargestLogitWith (activation : ℝ → ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : Prop :=
  ∀ token, token ≠ residueToken (answer question) →
    questionLogitsWith activation weights question token <
      questionLogitsWith activation weights question (residueToken (answer question))

/-- **Training with an analytic activation converges, or an offset or a gain reaches `bound`**, for
every schedule of small rates that are at least some `lowest > 0` in the end. The limit balances the
decay of the table and the matrices against the normalized gradient, and the gradient of the offsets
and the gains is `0` there. The gains start at `1`, so the first case says something for `bound > 1`
only. -/
theorem activationRun_converges (smooth : ∀ value, AnalyticAt ℝ activation value)
    (seen : Finset Question) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) :
    let slope : Weights (divisionShape shape) → Weights (divisionShape shape) := fun parameters =>
      WithLp.ofLp (gradient (meanLossWith activation seen) (WithLp.toLp 2 parameters))
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ lowest > 0, (∀ᶠ update in atTop, lowest ≤ rates update) →
      ∀ path : ℕ → Weights (divisionShape shape),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programFieldWith activation seen) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      (∃ step coordinate, ¬ decays coordinate ∧ bound ≤ |path step coordinate|) ∨
      ∃ limit : Weights (divisionShape shape), Tendsto path atTop (𝓝 limit) ∧
        ∀ coordinate, if decays coordinate then decay * limit coordinate =
            -(slope limit coordinate / (|slope limit coordinate| + eps))
          else slope limit coordinate = 0 :=
  scheduledAdamW_converges (analyticAt_meanLossWith smooth seen) (fun _ => offsetDamping_pos _)
    (fun _ => offsetDamping_le_one _) (fun _ _ => offsetDamping_of_decays _)
    (locallyLipschitz_offsetDamping (analyticAt_meanLossWith smooth seen)) beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound

/-- **Training with an analytic activation keeps the right answers.** If the energy written out here
is below `log 2 / N` after the update `first`, then after every update from `first` on, an offset or
a gain has passed `bound`, or each of the `N` seen triples has its strictly largest logit at
`a / b + c`. The schedule is any with rates in `[0, rateBound]`, a cooldown included. The recorded
runs do not have such an energy: see the head of this file. -/
theorem activationRun_keeps_right (smooth : ∀ value, AnalyticAt ℝ activation value)
    (seen : Finset Question) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) (weight_pos : 0 < weight) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path : ℕ → Weights (divisionShape shape),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programFieldWith activation seen) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      let point : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape shape)) := fun step =>
        WithLp.toLp 2 (path step)
      let energy : ℕ → ℝ := fun step => meanLossWith activation seen (point step) +
        eps * (∑ coordinate, if decays coordinate then -|path step coordinate| -
          Real.log (1 - decay * |path step coordinate|) / decay else 0) +
        weight * (∑ past ∈ Finset.range step,
          max beta1 √beta2 ^ (step - past) * dist (point (past + 1)) (point past)) ^ 2
      ∀ first, energy first < Real.log 2 / seen.card → ∀ later ≥ first,
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
          ∀ question ∈ seen, LargestLogitWith activation (path later) question := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_runEnergy_le (decays := decays)
    (analyticAt_meanLossWith (shape := shape) smooth seen) (fun _ => offsetDamping_pos _)
    (fun _ => offsetDamping_le_one _) (fun _ _ => offsetDamping_of_decays _)
    (locallyLipschitz_offsetDamping (analyticAt_meanLossWith smooth seen)) beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound weight_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rates rates_mem path run near point energy first small later after
  refine or_iff_not_imp_left.2 fun free => ?_
  push Not at free
  obtain ⟨above, below⟩ := keeps rates rates_mem path run near first later after
    fun past before coordinate undecayed => free past before coordinate (by simpa using undecayed)
  simp only [runEnergy_eq] at above below
  exact DirichletClocks.forall_correct_of_mean_lt seen
    (questionLogitsWith activation (path later)) (fun question => residueToken (answer question))
    ((above.trans below).trans_lt small)

/-- With `Down` zero the activation has no effect on the logits. -/
theorem questionLogitsWith_eq_of_down_eq_zero (first second : ℝ → ℝ)
    {weights : Weights (divisionShape shape)}
    (zero : ∀ block input output, weights (.down block input output) = 0) :
    questionLogitsWith first weights = questionLogitsWith second weights := by
  have writes (activation : ℝ → ℝ) : feedForwardWriteWith activation weights = fun _ _ _ => 0 := by
    funext block row channel
    simp [feedForwardWriteWith, Landscape.Neural.dense, Landscape.Neural.rmsNorm, zero]
  have blocks : visitWith (length := 3) first weights = visitWith second weights := by
    funext block rows place
    simp only [visitWith, writes]
  have passes : passWith (length := 3) first weights = passWith second weights := by
    funext rows
    simp only [passWith, blocks]
  funext question token
  simp only [questionLogitsWith, logitsWith, passes]

/-- With `Down` zero the activation has no effect on the loss. -/
theorem meanLossWith_eq_of_down_eq_zero (first second : ℝ → ℝ) (seen : Finset Question)
    {weights : Weights (divisionShape shape)}
    (zero : ∀ block input output, weights (.down block input output) = 0) :
    meanLossWith first seen (WithLp.toLp 2 weights) =
      meanLossWith second seen (WithLp.toLp 2 weights) :=
  congrArg (fun scores => Landscape.Neural.meanCrossEntropy seen scores fun question =>
    residueToken (answer question)) (questionLogitsWith_eq_of_down_eq_zero first second zero)


/-! The witnesses, for SiLU at the trained shape and the constants of the seeds. The last example
has the program's whole schedule for any number of updates, from the checkpoint `summandRow` with
the one seen question `(0, 1, 5)`, whose energy is below `log 2` before the first update. Its `Down`
is `0`, so SiLU does nothing at the start; `StaysZeros` has starts with every weight in use. -/

example (seen : Finset Question) := activationRun_converges (shape := trainedShape) analyticAt_silu
  seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
  (startRadius := 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) 2

example : ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound → ∀ updates : ℕ,
    let run := scheduledAdamRun
      (scheduleRate rate (programWarmup updates) (programCooldown updates) updates)
      (coordinateDecay (1 / 100) decays) (9 / 10) (49 / 50) (1 / 10 ^ 8)
      (fun _ => programFieldWith (shape := trainedShape) silu {((0, 1), 5)})
      (summandRow ((0, 1), 5))
    ∀ later, (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
        2 < |(run past).params coordinate|) ∨
      LargestLogitWith (shape := trainedShape) silu (run later).params ((0, 1), 5) := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := activationRun_keeps_right (shape := trainedShape)
    analyticAt_silu {((0, 1), 5)} (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8)
    (decay := 1 / 100) (startRadius := 1) (weight := 1) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) 2 one_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rate rate_nonneg rate_le updates run later
  have rates_mem (update : ℕ) := scheduleRate_mem rate_nonneg (programWarmup updates)
    (programCooldown updates) updates update
  refine (keeps _ (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans rate_le⟩) _
    (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) (fun coordinate _ => abs_summandRow_le _
      coordinate) 0 ?_ later (Nat.zero_le _)).imp_right fun right =>
        right _ (Finset.mem_singleton_self _)
  have same := meanLossWith_eq_of_down_eq_zero (shape := trainedShape) silu (boundedSilu 6)
    {((0, 1), 5)} (weights := summandRow ((0, 1), 5)) fun _ _ _ => rfl
  have low := energy_summandRow_lt 6 (question := ((0, 1), 5)) rfl
  rw [← meanLossWith_boundedSilu, ← same] at low
  rw [Finset.card_singleton, Nat.cast_one, div_one]
  refine (add_eq_left.2 ?_).trans_lt low
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero]

end Transformer.CapriMilli.V3
