module

public import Transformer.CapriMilli.V3.StaysWrong

/-!
# The network, the constants and the schedule of the ten seeds: how many triples can be wrong

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`, with the decay `0.01`,
`β = (0.9, 0.98)` and `ε = 10⁻⁸`; `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, for the
rate (`scheduleRate`). Real arithmetic, every update on all seen triples.

`seedRun` is such a run. `seedRun_wrong_le`: from every start in the decay box, after any update, at
most `N (loss + ε penalty) / log 2` of the `N` seen triples are wrong, with the loss and the penalty
of the start, or an offset or a gain has passed `bound`. The start can be any weights, those of a
recorded run among them; the moments begin at `0`. The numbers for the ten seeds are in
`StaysWrong`.

`bound` is any number. In the weight files of the ten seeds the gains reach `90.7` and the offsets
`12.7`, and in 21 other runs of the same recipe `100` and `13.5`. So a useful `bound` is above
`100`; with `2`, as in some examples of this folder, the runs are in the case that something passes
it.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.FlatSpectrum.Training (adamPenalty)
open Grokking.Protocol (AdamState)
open Grokking.Protocol.AdamConvergence
open Landscape.Neural (analyticAt_silu silu)

/-- The run of the ten seeds on all seen triples at once: SiLU, the shape, the constants and the
schedule of the program for `updates` updates, with the peak rate `rate`. -/
noncomputable def seedRun (seen : Finset Question) (rate : ℝ) (updates : ℕ)
    (start : Weights trainedShape) : ℕ → AdamState (Coordinate trainedShape) :=
  scheduledAdamRun (scheduleRate rate (programWarmup updates) (programCooldown updates) updates)
    (coordinateDecay (1 / 100) decays) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun _ => programFieldWith (shape := trainedShape) silu seen) start

/-- The penalty of the decayed numbers at the decay `0.01`: about `0.005` times their squares. -/
noncomputable def seedPenalty (weights : Weights trainedShape) : ℝ :=
  ∑ coordinate, if decays coordinate then adamPenalty (1 / 100) (weights coordinate) else 0

/-- **The seeds' network and constants: how many seen triples can be wrong.** For every small peak
rate, any number of updates and every start in the decay box: after every update an offset or a gain
has passed `bound`, or the wrong ones among the `N` seen triples, times `log 2`, are at most
`N (loss + 10⁻⁸ (penalty - penalty later))`, the loss and the first penalty at the start. The later
penalty is not negative, so it can be left out. `rateBound` is not computed, so the rate `0.01` of
the seeds is not covered, and the seeds draw batches. -/
theorem seedRun_wrong_le (seen : Finset Question) {startRadius : ℝ} (radius_lt : startRadius < 100)
    (bound : ℝ) : ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound → ∀ (updates : ℕ)
      (start : Weights trainedShape),
      (∀ coordinate, decays coordinate → |start coordinate| ≤ startRadius) →
      let run := seedRun seen rate updates start
      ∀ later, (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
          bound < |(run past).params coordinate|) ∨
        (wrongTriples (shape := trainedShape) silu seen (run later).params).card * Real.log 2 ≤
          seen.card * (meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 start) +
            1 / 10 ^ 8 * (seedPenalty start - seedPenalty (run later).params)) := by
  obtain ⟨rateBound, rateBound_pos, counts⟩ := activationRun_wrong_le (shape := trainedShape)
    analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8)
    (decay := 1 / 100) (startRadius := startRadius) (weight := 1) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by linarith) bound one_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rate rate_nonneg rate_le updates start near run later
  have rates_mem (update : ℕ) := scheduleRate_mem rate_nonneg (programWarmup updates)
    (programCooldown updates) updates update
  refine (counts _ (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans rate_le⟩) _
    (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) near 0 later (Nat.zero_le _)).imp_right
      fun few => few.trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  beta_reduce
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, zero_sub, one_mul]
  exact add_le_of_nonpos_right (neg_nonpos.2 (sq_nonneg _))

/-! The witnesses. The first has any seen triples and any start whose numbers are at most `1`. The
second has the checkpoint `summandRow` and the one seen question `(0, 1, 5)`, and speaks of the
updates after which the penalty has fallen by at most `10⁶`. -/

example (seen : Finset Question) (start : Weights trainedShape)
    (small : ∀ coordinate, |start coordinate| ≤ 1) : ∃ rate > 0, ∀ later,
      (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
        128 < |(seedRun seen rate 441047 start past).params coordinate|) ∨
      (wrongTriples (shape := trainedShape) silu seen
        (seedRun seen rate 441047 start later).params).card * Real.log 2 ≤
          seen.card * (meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 start) +
            1 / 10 ^ 8 * (seedPenalty start -
              seedPenalty (seedRun seen rate 441047 start later).params)) := by
  obtain ⟨rate, rate_pos, counts⟩ := seedRun_wrong_le seen (startRadius := 1) (by norm_num) 128
  exact ⟨rate, rate_pos, counts rate rate_pos.le le_rfl 441047 start fun coordinate _ =>
    small coordinate⟩

example : ∃ rate > 0, ∀ later, seedPenalty (summandRow ((0, 1), 5)) ≤ seedPenalty
      (seedRun {((0, 1), 5)} rate 441047 (summandRow ((0, 1), 5)) later).params + 10 ^ 6 →
    (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧ 128 <
      |(seedRun {((0, 1), 5)} rate 441047 (summandRow ((0, 1), 5)) past).params coordinate|) ∨
    LargestLogitWith (shape := trainedShape) silu
      (seedRun {((0, 1), 5)} rate 441047 (summandRow ((0, 1), 5)) later).params ((0, 1), 5) := by
  obtain ⟨rate, rate_pos, right⟩ := activationRun_right_while (shape := trainedShape)
    analyticAt_silu {((0, 1), 5)} (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8)
    (decay := 1 / 100) (startRadius := 1) (weight := 1) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) 128 one_pos
  refine ⟨rate, rate_pos, fun later fallen => ?_⟩
  refine (right _ (scheduleRate_mem rate_pos.le (programWarmup 441047) (programCooldown 441047)
    441047) _ (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) (fun coordinate _ =>
      abs_summandRow_le _ coordinate) 0 later (Nat.zero_le _) ?_).imp_right fun all =>
        all _ (Finset.mem_singleton_self _)
  have same := meanLossWith_eq_of_down_eq_zero (shape := trainedShape) silu (boundedSilu 6)
    {((0, 1), 5)} (weights := summandRow ((0, 1), 5)) fun _ _ _ => rfl
  have loss_le := (same.trans (congrFun (meanLossWith_boundedSilu 6 _) _)).trans_le
    (meanLoss_summandRow_le 6 (question := ((0, 1), 5)) rfl)
  have := Real.one_sub_inv_le_log_of_pos (two_pos (α := ℝ))
  beta_reduce
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero, add_zero,
    Finset.card_singleton, Nat.cast_one, div_one]
  refine lt_of_le_of_lt (add_le_add loss_le (mul_le_mul_of_nonneg_left
    (sub_le_iff_le_add'.2 fallen) (by norm_num))) ?_
  norm_num at this ⊢
  linarith

end Transformer.CapriMilli.V3
