module

public import Transformer.CapriMilli.V3.StaysMemory
public import Transformer.CapriMilli.V3.StaysSeeds

/-!
# The seen triples stay right while the penalty has not fallen too far

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd` and `adamw`, for the schedule and the update.
The arithmetic is real, and every update sees all seen triples.

`activationRun_keeps_right` asks that the loss and `ε` times the whole penalty of the decay be below
`log 2 / N`, and no weight file of the ten seeds has that. But at small rates the energy does not
rise, so the loss can rise only by what the penalty falls. So for any two updates `first ≤ later` of
a run with small rates, until an offset or a gain passes `bound`:

* the loss after `later` is at most that after `first`, plus `ε` times the fall of the penalty
  between them, plus a margin (`activationRun_loss_le`);
* all `N` seen triples are right after `later` if the penalty has fallen by at most
  `(log 2 / N - loss first - margin) / ε` (`activationRun_right_while_penalty`);
* for the network, the constants and the schedule of the ten seeds: `seedRun_wrong_le_from`, how
  many can be wrong, and `seedRun_right_while`.

`activationRun_right_while` in `StaysWrong` is nearly this. Its condition has the squared memory of
the past steps after `first`, which no weight file tells. Here a margin stands in its place, any
number above `0` that is chosen before the rates (`StaysMemory`). So the condition can be checked on
the weights after `first` and after `later`. At the start of a run this memory is `0`: for
`first = 0` the older theorem gives this one, and without a margin. What is new is for later updates
only. `StaysHalf` says what the recorded files give.

What this does not give. The bound of the rates is positive and not computed, and the one of this
proof is below `1.3 · 10⁻¹¹` at the constants of the seeds (`StaysMemory`). The updates of the seeds
see `2048` drawn windows. That the loss is below `log 2 / N` after some update is a condition, and
so is the penalty later on; `StaysRates` bounds how fast it can fall. Nothing is said of the triples
that are not seen.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.FlatSpectrum.Training (adamPenalty)
open Grokking.Protocol.AdamConvergence
open Landscape.Neural (analyticAt_silu silu)

variable {shape : Shape} {activation : ℝ → ℝ} {beta1 beta2 eps decay startRadius margin : ℝ}

/-- `Σ h` over the decayed numbers, with `h(x) = -|x| - log(1 - decay |x|) / decay`. -/
noncomputable def decayedPenalty (decay : ℝ) (weights : Weights (divisionShape shape)) : ℝ :=
  ∑ coordinate, if decays coordinate then adamPenalty decay (weights coordinate) else 0

/-- **The loss rises by at most `ε` times the fall of the penalty, and the margin**, from any update
of a run to any later one, or an offset or a gain has passed `bound`. -/
theorem activationRun_loss_le (smooth : ∀ value, AnalyticAt ℝ activation value)
    (seen : Finset Question) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) (margin_pos : 0 < margin) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path : ℕ → Weights (divisionShape shape),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programFieldWith activation seen) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      ∀ first later, first ≤ later →
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
          meanLossWith activation seen (WithLp.toLp 2 (path later)) ≤
            meanLossWith activation seen (WithLp.toLp 2 (path first)) +
              eps * (decayedPenalty decay (path first) - decayedPenalty decay (path later)) +
                margin := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_penalizedLoss_le (decays := decays)
    (analyticAt_meanLossWith (shape := shape) smooth seen) (fun _ => offsetDamping_pos _)
    (fun _ => offsetDamping_le_one _) (fun _ _ => offsetDamping_of_decays _)
    (locallyLipschitz_offsetDamping (analyticAt_meanLossWith smooth seen)) beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound margin_pos
  refine ⟨rateBound, rateBound_pos, fun rates rates_mem path run near first later after =>
    or_iff_not_imp_left.2 fun free => ?_⟩
  push Not at free
  have below := keeps rates rates_mem path run near first later after
    fun past before coordinate undecayed => free past before coordinate (by simpa using undecayed)
  change meanLossWith activation seen (WithLp.toLp 2 (path later)) +
    eps * decayedPenalty decay (path later) ≤ meanLossWith activation seen
      (WithLp.toLp 2 (path first)) + eps * decayedPenalty decay (path first) + margin at below
  linarith

/-- **All seen triples are right for as long as the penalty has fallen by at most
`(log 2 / N - loss - margin) / ε`** since any update of the run, with the loss after that update, or
an offset or a gain has passed `bound`. For `first = 0` this is a case of
`activationRun_right_while`. -/
theorem activationRun_right_while_penalty (smooth : ∀ value, AnalyticAt ℝ activation value)
    (seen : Finset Question) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) (margin_pos : 0 < margin) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path : ℕ → Weights (divisionShape shape),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programFieldWith activation seen) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      ∀ first later, first ≤ later →
        decayedPenalty decay (path first) - decayedPenalty decay (path later) ≤
          (Real.log 2 / seen.card - meanLossWith activation seen (WithLp.toLp 2 (path first)) -
            margin) / eps →
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
          ∀ question ∈ seen, LargestLogitWith activation (path later) question := by
  obtain ⟨rateBound, rateBound_pos, rises⟩ := activationRun_loss_le (shape := shape) smooth seen
    beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound
    (half_pos margin_pos)
  refine ⟨rateBound, rateBound_pos, fun rates rates_mem path run near first later after fallen =>
    (rises rates rates_mem path run near first later after).imp_right fun loss_le => ?_⟩
  rw [le_div_iff₀' eps_pos] at fallen
  exact DirichletClocks.forall_correct_of_mean_lt seen
    (questionLogitsWith activation (path later)) (fun question => residueToken (answer question))
    (loss_le.trans_lt (by linarith))

/-- **The seeds' network and constants: how many seen triples can be wrong, from any update on.**
After the update `later` an offset or a gain has passed `bound`, or the wrong ones among the `N`
seen triples, times `log 2`, are at most `N` times: the loss after `first`, `10⁻⁸` times the fall of
the penalty since then, and the margin. `seedRun_wrong_le` is the case of `first = 0`, without the
margin. -/
theorem seedRun_wrong_le_from (seen : Finset Question) (radius_lt : startRadius < 100) (bound : ℝ)
    (margin_pos : 0 < margin) : ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound →
      ∀ (updates : ℕ) (start : Weights trainedShape),
      (∀ coordinate, decays coordinate → |start coordinate| ≤ startRadius) →
      let run := seedRun seen rate updates start
      let loss : ℕ → ℝ := fun step =>
        meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run step).params)
      ∀ first later, first ≤ later → (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
          bound < |(run past).params coordinate|) ∨
        (wrongTriples (shape := trainedShape) silu seen (run later).params).card * Real.log 2 ≤
          seen.card * (loss first + 1 / 10 ^ 8 *
            (seedPenalty (run first).params - seedPenalty (run later).params) + margin) := by
  obtain ⟨rateBound, rateBound_pos, rises⟩ := activationRun_loss_le (shape := trainedShape)
    analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8)
    (decay := 1 / 100) (startRadius := startRadius) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by linarith) bound margin_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_le updates start near => ?_⟩
  intro run loss first later after
  have rates_mem (update : ℕ) := scheduleRate_mem rate_nonneg (programWarmup updates)
    (programCooldown updates) updates update
  refine (rises _ (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans rate_le⟩) _
    (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) near first later after).imp_right ?_
  exact fun loss_le =>
      (card_wrong_mul_log_two_le (shape := trainedShape) silu seen _).trans
        (mul_le_mul_of_nonneg_left loss_le (Nat.cast_nonneg _))

/-- **The seeds' network and constants: the seen triples stay right while the penalty has not
fallen too far.** For every small peak rate, any number of updates and every start in the decay box:
if after `first` the loss is below `log 2 / N` by at least the margin, and by the update `later` the
penalty has fallen by at most `10⁸` times what is left, then after `later` an offset or a gain has
passed `bound` or all `N` seen triples are right. `rateBound` depends on the margin, on `seen`, on
`startRadius` and on `bound`. -/
theorem seedRun_right_while (seen : Finset Question) (radius_lt : startRadius < 100) (bound : ℝ)
    (margin_pos : 0 < margin) : ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound →
      ∀ (updates : ℕ) (start : Weights trainedShape),
      (∀ coordinate, decays coordinate → |start coordinate| ≤ startRadius) →
      let run := seedRun seen rate updates start
      let loss : ℕ → ℝ := fun step =>
        meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run step).params)
      ∀ first later, first ≤ later →
        seedPenalty (run first).params - seedPenalty (run later).params ≤
          10 ^ 8 * (Real.log 2 / seen.card - loss first - margin) →
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
          bound < |(run past).params coordinate|) ∨
        ∀ question ∈ seen,
          LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  obtain ⟨rateBound, rateBound_pos, right⟩ := activationRun_right_while_penalty
    (shape := trainedShape) analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50)
    (eps := 1 / 10 ^ 8) (decay := 1 / 100) (startRadius := startRadius) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by linarith) bound margin_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_le updates start near => ?_⟩
  intro run loss first later after fallen
  have rates_mem (update : ℕ) := scheduleRate_mem rate_nonneg (programWarmup updates)
    (programCooldown updates) updates update
  exact right _ (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans rate_le⟩) _
    (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) near first later after
      (fallen.trans_eq (by
        rw [div_div_eq_mul_div, div_one]
        exact mul_comm _ _))

/-! The witnesses, for SiLU at the shape and the constants of the seeds, with any seen triples and
`128` as the bound of the offsets and the gains. `StaysStart` has runs in which the condition holds
after every update `first`, with a decay below that of the seeds. -/

example (seen : Finset Question) := activationRun_loss_le (shape := trainedShape) analyticAt_silu
  seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
  (startRadius := 50) (margin := 1 / 10 ^ 9) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) 128 (by norm_num)

example (seen : Finset Question) := activationRun_right_while_penalty (shape := trainedShape)
  analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
  (startRadius := 50) (margin := 1 / 10 ^ 9) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) 128 (by norm_num)

example (seen : Finset Question) := seedRun_wrong_le_from seen (startRadius := 50) (by norm_num) 128
  (margin := 1 / 10 ^ 9) (by norm_num)

end Transformer.CapriMilli.V3
