module

public import Transformer.CapriMilli.V3.StaysFall
public import Transformer.CapriMilli.V3.StaysWhile

/-!
# The seen triples stay right for a while that the weights tell

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd` and `adamw`, for the schedule and the update.
The arithmetic is real, and every update sees all seen triples.

`activationRun_right_while_penalty` has two conditions on what comes after the update `first`: the
penalty may not fall too far, and no offset or gain may pass `bound`. Both take time. The penalty
falls by at most `penaltySpeed` of the weights after `first` times the sum of the rates
(`StaysFall`), and an offset or a gain moves by at most `1.7` times this sum (`StaysSpeed`). So the
two can be left out while the rates have not added up to too much
(`activationRun_right_while_rates`; `seedRun_right_while_rates` for the constants and the schedule
of the ten seeds). What remains is the loss after `first` and that sum.

What this does not give. The time is short: `StaysHalf` has the numbers for the recorded files. The
bound of the rates is positive and not computed, and that of the proof is far below the rates of the
seeds (`StaysMemory`). That the loss is below `log 2 / N` after some update stays a condition.
Nothing is said of the triples that are not seen, or of updates on drawn batches.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.AdamW (native_initialized_direction_ceiling native_original_square_root_ceiling
  nativeMomentSquareScale)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol.AdamConvergence
open Landscape.Neural (analyticAt_silu silu)

variable {shape : Shape} {activation : ℝ → ℝ}
  {beta1 beta2 eps decay startRadius size margin : ℝ}

/-- **All seen triples are right until the rates have added up to more than the weights after
`first` allow.** Take full-batch AdamW with an analytic activation and `β₁² < β₂`, from any start
with the decayed numbers at most `startRadius`, inside of the decay box, and the others at most
`freeRadius`, with any schedule of rates in `[0, rateBound]`. Let the loss after `first`, `ε` times
`penaltySpeed` of the weights after `first` times the sum of the rates since then, and the margin be
together at most `log 2 / N`, and let all rates up to `later` add up to at most `total`. Then all
`N` seen triples are right after `later`.

`size` is any bound of the corrected directions. `rateBound` depends on `total`, the radii, the
margin and `seen`. It is not computed. -/
theorem activationRun_right_while_rates (smooth : ∀ value, AnalyticAt ℝ activation value)
    (seen : Finset Question) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_lt : beta2 < 1) (betas : beta1 ^ 2 < beta2)
    (size_ge : √(nativeMomentSquareScale beta1 beta2) ≤ size) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (startRadius_lt : decay * startRadius < 1) (freeRadius total : ℝ)
    (margin_pos : 0 < margin) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path : ℕ → Weights (divisionShape shape),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programFieldWith activation seen) path →
      (∀ coordinate, |path 0 coordinate| ≤ if decays coordinate then startRadius else freeRadius) →
      ∀ first later, first ≤ later → ∑ past ∈ Finset.range later, rates (past + 1) ≤ total →
        meanLossWith activation seen (WithLp.toLp 2 (path first)) +
          eps * (penaltySpeed decays decay size (path first) *
            ∑ past ∈ Finset.Ico first later, rates (past + 1)) + margin ≤
              Real.log 2 / seen.card →
        ∀ question ∈ seen, LargestLogitWith activation (path later) question := by
  have beta2_nonneg : 0 ≤ beta2 := (sq_nonneg _).trans betas.le
  obtain ⟨keepRate, keepRate_pos, keeps⟩ := activationRun_right_while_penalty (shape := shape)
    smooth seen beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt
    (freeRadius + size * total) margin_pos
  obtain ⟨boxRate, boxRate_pos, inside⟩ := exists_rateBound_inside (decays := decays)
    (analyticAt_meanLossWith (shape := shape) smooth seen)
    (locallyLipschitz_offsetDamping (analyticAt_meanLossWith smooth seen)) beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt (freeRadius + size * total)
  refine ⟨min (1 / decay) (min keepRate boxRate), by positivity,
    fun rates rates_mem path run near first later after short small => ?_⟩
  have rates_nonneg (update : ℕ) := (rates_mem update).1
  have keep (update : ℕ) : rates update * decay ≤ 1 :=
    (le_div_iff₀ decay_pos).1 ((rates_mem update).2.trans (min_le_left _ _))
  have rates_keep (update : ℕ) : 0 ≤ rates update ∧ rates update ≤ keepRate :=
    ⟨(rates_mem update).1, (rates_mem update).2.trans ((min_le_right _ _).trans (min_le_left _ _))⟩
  have rates_box (update : ℕ) : 0 ≤ rates update ∧ rates update ≤ boxRate :=
    ⟨(rates_mem update).1, (rates_mem update).2.trans ((min_le_right _ _).trans (min_le_right _ _))⟩
  have directions_le (coordinate : Coordinate (divisionShape shape)) (step : ℕ) :=
    (native_initialized_direction_ceiling beta1 beta2 eps (seenGradient
      (fun _ => programFieldWith activation seen) path coordinate) (step + 1) beta1_nonneg beta1_lt
        beta2_lt betas eps_pos (Nat.succ_pos step)).trans size_ge
  have near_decayed (coordinate) (decayed : decays (shape := divisionShape shape) coordinate) :
      |path 0 coordinate| ≤ startRadius := by simpa [decayed] using near coordinate
  have free := abs_undecayed_le run rates_nonneg directions_le (freeRadius := freeRadius)
    (fun coordinate undecayed => by simpa [undecayed] using near coordinate) short
  have fallen := sum_penalty_sub_le decay_pos run rates_nonneg keep directions_le after
    (inside rates rates_box path run near_decayed first fun past before =>
      free past (before.trans after))
    (inside rates rates_box path run near_decayed later free)
  refine (keeps rates rates_keep path run near_decayed first later after
    ((le_div_iff₀' eps_pos).2 ?_)).resolve_left ?_
  · have := mul_le_mul_of_nonneg_left fallen eps_pos.le
    simp only [decayedPenalty]
    linarith
  · rintro ⟨past, before, coordinate, undecayed, passes⟩
    exact (free past before coordinate undecayed).not_gt passes

/-- `penaltySpeed` at the decay `0.01` and with the directions of `β = (0.9, 0.98)`, which are below
`1.7`: how much `seedPenalty` can fall while the rates add up to `1`. -/
noncomputable def seedPenaltySpeed (weights : Weights trainedShape) : ℝ :=
  penaltySpeed decays (1 / 100) (17 / 10) weights

/-- With no decayed number above `50` this is at most `2.2` for each of the `405664` numbers. -/
theorem seedPenaltySpeed_le {weights : Weights trainedShape}
    (small : ∀ coordinate, decays coordinate → |weights coordinate| ≤ 50) :
    seedPenaltySpeed weights ≤ 892461 := by
  refine (penaltySpeed_le (by norm_num) (by norm_num) (by norm_num) (by norm_num) small).trans ?_
  rw [card_coordinate_trained]
  norm_num

/-- The sum of the rates of the updates `first + 1` to `later` of `seedRun`. -/
noncomputable def seedRateSum (rate : ℝ) (updates first later : ℕ) : ℝ :=
  ∑ past ∈ Finset.Ico first later,
    scheduleRate rate (programWarmup updates) (programCooldown updates) updates (past + 1)

theorem seedRateSum_nonneg {rate : ℝ} (rate_nonneg : 0 ≤ rate) (updates first later : ℕ) :
    0 ≤ seedRateSum rate updates first later :=
  Finset.sum_nonneg fun _ _ => (scheduleRate_mem rate_nonneg _ _ _ _).1

/-- Each of these rates is at most the peak rate. -/
theorem seedRateSum_le {rate : ℝ} (rate_nonneg : 0 ≤ rate) (updates first later : ℕ) :
    seedRateSum rate updates first later ≤ (later - first : ℕ) * rate := by
  refine (Finset.sum_le_card_nsmul _ _ rate fun _ _ =>
    (scheduleRate_mem rate_nonneg _ _ _ _).2).trans_eq ?_
  rw [Nat.card_Ico, nsmul_eq_mul]

/-- **The seeds' network and constants: the seen triples stay right until the rates have added up to
more than the weights after `first` allow**, for every small peak rate, any number of updates and
every start with the table and the matrices at most `startRadius < 100` and the offsets and the
gains at most `freeRadius`. No condition is on the weights after `later`. `rateBound` depends on
`total`, the radii, the margin and `seen`; it is not computed, and the seeds draw batches. -/
theorem seedRun_right_while_rates (seen : Finset Question) (radius_lt : startRadius < 100)
    (freeRadius total : ℝ) (margin_pos : 0 < margin) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound →
      ∀ (updates : ℕ) (start : Weights trainedShape),
      (∀ coordinate, |start coordinate| ≤ if decays coordinate then startRadius else freeRadius) →
      let run := seedRun seen rate updates start
      ∀ first later, first ≤ later → seedRateSum rate updates 0 later ≤ total →
        meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run first).params) +
          1 / 10 ^ 8 *
            (seedPenaltySpeed (run first).params * seedRateSum rate updates first later) + margin ≤
              Real.log 2 / seen.card →
        ∀ question ∈ seen,
          LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  obtain ⟨rateBound, rateBound_pos, right⟩ := activationRun_right_while_rates
    (shape := trainedShape) analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50)
    (eps := 1 / 10 ^ 8) (decay := 1 / 100) (startRadius := startRadius) (size := 17 / 10)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) native_original_square_root_ceiling.le
    (by norm_num) (by norm_num) (by linarith) freeRadius total margin_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_le updates start near => ?_⟩
  intro run first later after short small
  have rates_mem (update : ℕ) := scheduleRate_mem rate_nonneg (programWarmup updates)
    (programCooldown updates) updates update
  rw [seedRateSum, ← Finset.range_eq_Ico] at short
  exact right _ (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans rate_le⟩) _
    (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) near first later after short small

/-! The witnesses, for SiLU at the shape and the constants of the seeds, with any seen triples and
rates that add up to at most `1`. `StaysIdle` has a run in which the condition holds. -/

example (seen : Finset Question) := activationRun_right_while_rates (shape := trainedShape)
  analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
  (startRadius := 50) (margin := 1 / 10 ^ 9) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  le_rfl (by norm_num) (by norm_num) (by norm_num) 50 1 (by norm_num)

example := seedPenaltySpeed_le (weights := summandRow ((0, 1), 5)) fun coordinate _ =>
  (abs_summandRow_le _ coordinate).trans (by norm_num)

example : seedRateSum 1 441047 0 100 ≤ 100 * 1 := by
  simpa using seedRateSum_le (rate := 1) zero_le_one 441047 0 100

end Transformer.CapriMilli.V3
