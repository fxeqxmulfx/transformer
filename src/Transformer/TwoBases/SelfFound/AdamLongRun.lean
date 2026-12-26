module

public import Transformer.TwoBases.SelfFound.AdamLong
public import Transformer.TwoBases.SelfFound.JointTableLoss

/-!
# Runs of AdamW on all questions that do not raise the loss

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for the update.

* `adam_run_falls`: AdamW on all questions, from a start with a slope and with little weight decay
  in the update. For every number of updates there is a rate below which none of them raises the
  loss. So the hypotheses of `adam_run_stays_right` hold for runs of any length, with moments that
  remember all of it.
* `exists_low_slope`: a network with a loss below `rightLevel` that is no critical point.
* `adam_run_right`: so Adam without weight decay in the update keeps all answers right for as many
  updates as one likes, from some start and at some rate.

**What this does not say.** How small the rates are, or that one of them does for ever. Nothing is
said about batches here, for which `eventually_fresh` has the condition. And at a critical
point no weight decay is little: no update that moves the weights is safe there (`not_isSafeStep`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Grokking.AdamW
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {decay wear beta1 beta2 eps : ℝ}

section Rest

variable (start : Part k l → ℝ) (step : ℕ) (part : Part k l)

/-- A run that stands still divides by the size of its one slope and `eps`. -/
lemma adamSpread_rest (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) :
    adamSpread beta2 eps (fun _ => wholeSlope decay) (fun _ => start) step part =
      |wholeSlope decay start part| + eps := by
  have left : 1 - beta2 ^ (step + 1) ≠ 0 :=
    (sub_pos.mpr (pow_lt_one₀ beta2_nonneg beta2_lt step.succ_ne_zero)).ne'
  have moment : secondMomentAt beta2 (seenGradient (fun _ => wholeSlope decay)
      (fun _ => start) part) (step + 1) = beta2 ^ (step + 1) * 0 +
        (1 - beta2 ^ (step + 1)) * wholeSlope decay start part ^ 2 :=
      moment_constant _ (wholeSlope decay start part ^ 2) _ _
  rw [adamSpread, moment, mul_zero, zero_add, mul_div_cancel_left₀ _ left, Real.sqrt_sq_eq_abs]

/-- A run that stands still has the direction of its first update for ever. -/
lemma adamDirection_rest (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) :
    adamDirection wear beta1 beta2 eps (fun _ => wholeSlope decay) (fun _ => start) step part =
      wear * start part +
        wholeSlope decay start part / (|wholeSlope decay start part| + eps) := by
  have left : 1 - beta1 ^ (step + 1) ≠ 0 :=
    (sub_pos.mpr (pow_lt_one₀ beta1_nonneg beta1_lt step.succ_ne_zero)).ne'
  have moment : firstMomentAt beta1 (seenGradient (fun _ => wholeSlope decay)
      (fun _ => start) part) (step + 1) = beta1 ^ (step + 1) * 0 +
        (1 - beta1 ^ (step + 1)) * wholeSlope decay start part :=
      moment_constant _ (wholeSlope decay start part) _ _
  rw [adamDirection, historyDirection, moment, mul_zero, zero_add, mul_div_cancel_left₀ _ left,
    ← adamSpread_rest (eps := eps) start step part beta2_nonneg beta2_lt]
  rfl

end Rest

variable [DecidableEq k] [DecidableEq l]

/-- **For every number of updates there is a rate below which AdamW does not raise the loss.** The
updates see all questions, and the weight decay `wear` in them is little beside the slope of the
start. If the start is below `rightLevel decay`, for a weight decay of the loss of at most `2 / 3`,
all `903264` answers are right after each of these updates.

**What it does not say**: how small the rate has to be, or that one rate does for ever. -/
theorem adam_run_falls (decay_pos : 0 < decay) (eps_pos : 0 < eps) (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) {start : Part k l → ℝ}
    (little : wear ^ 2 * ∑ part, start part ^ 2 * (|wholeSlope decay start part| + eps) <
      ∑ part, wholeSlope decay start part ^ 2 / (|wholeSlope decay start part| + eps))
    (last : ℕ) : ∃ largest > (0 : ℝ), ∀ rate, 0 < rate → rate ≤ largest → ∀ step ≤ last,
      jointLoss decay (fromParts (scheduledAdamRun (fun _ => rate) (fun _ => wear) beta1 beta2 eps
          (fun _ => wholeSlope decay) start step).params) ≤ jointLoss decay (fromParts start) ∧
        (decay ≤ 2 / 3 → jointLoss decay (fromParts start) < rightLevel decay →
          ∀ question, PicksFirst (fromParts (scheduledAdamRun (fun _ => rate) (fun _ => wear)
            beta1 beta2 eps (fun _ => wholeSlope decay) start step).params) question
              (answer question)) := by
  have strict (step : ℕ) : ∑ part, adamSpread beta2 eps (fun _ => wholeSlope decay)
        (fun _ => start) step part * adamDirection wear beta1 beta2 eps
          (fun _ => wholeSlope decay) (fun _ => start) step part ^ 2 <
      2 * ∑ part, wholeSlope decay start part * adamDirection wear beta1 beta2 eps
        (fun _ => wholeSlope decay) (fun _ => start) step part := by
    simp only [adamSpread_rest start step _ beta2_nonneg beta2_lt,
      adamDirection_rest start step _ beta1_nonneg beta1_lt beta2_nonneg beta2_lt]
    have same : 2 * ∑ part, wholeSlope decay start part * (wear * start part +
          wholeSlope decay start part / (|wholeSlope decay start part| + eps)) =
        ∑ part, (|wholeSlope decay start part| + eps) * (wear * start part +
          wholeSlope decay start part / (|wholeSlope decay start part| + eps)) ^ 2 +
        (∑ part, wholeSlope decay start part ^ 2 / (|wholeSlope decay start part| + eps) -
          wear ^ 2 * ∑ part, start part ^ 2 * (|wholeSlope decay start part| + eps)) := by
      rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
      refine sum_congr rfl fun part _ => ?_
      have : |wholeSlope decay start part| + eps ≠ 0 := by positivity
      field_simp
      ring
    linarith
  have updates (rate : ℝ) := isMinibatchPath_scheduledAdamRun (fun _ => rate) (fun _ => wear) beta1
    beta2 eps (fun _ => wholeSlope decay) start
  have all := (eventually_all_finset (range last)).mpr fun step _ =>
    eventually_fresh eps_pos (fun _ => continuous_wholeSlope decay) updates
      (fun _ => rfl) step (strict step)
  obtain ⟨largest, largest_pos, inside⟩ := mem_nhdsGT_iff_exists_Ioc_subset.mp all
  refine ⟨largest, largest_pos, fun rate rate_pos rate_le step early => ?_⟩
  have each (step : ℕ) (early : step < last) :=
    inside ⟨rate_pos, rate_le⟩ step (mem_range.mpr early)
  exact adam_run_stays_right decay_pos eps_pos (updates rate) (fun _ => rate_pos.le) (moment := 0)
    (fun _ => 1) (fun step _ early => (each step early).1) (fun step _ early =>
      (each step early).2.1) (fun step _ early => (each step early).2.2) step.zero_le early

omit [DecidableEq k] [DecidableEq l] in
/-- The loss along the way from the network without weights to a network and on. -/
lemma hasDerivAt_scaled (decay : ℝ) (start : AllWeights k l) (scale : ℝ) :
    HasDerivAt (fun scale : ℝ => jointLoss decay (scale • start))
      (inner ℝ (gradient (jointLoss decay) (scale • start)) start) scale := by
  have move : HasDerivAt (fun scale : ℝ => scale • start) start scale := by
    simpa using (hasDerivAt_id scale).smul_const start
  exact ((analyticOnNhd_jointLoss decay) (scale • start)
    (Set.mem_univ _)).differentiableAt.hasGradientAt.hasFDerivAt.comp_hasDerivAt scale move

omit [DecidableEq k] [DecidableEq l] in
/-- Where the loss has a slope, no weight decay at all is little. -/
lemma little_of_slope (eps_pos : 0 < eps) {start : AllWeights k l}
    (steep : gradient (jointLoss decay) start ≠ 0) :
    0 ^ 2 * ∑ part, toParts start part ^ 2 * (|wholeSlope decay (toParts start) part| + eps) <
      ∑ part, wholeSlope decay (toParts start) part ^ 2 /
        (|wholeSlope decay (toParts start) part| + eps) := by
  obtain ⟨part, moves⟩ : ∃ part, wholeSlope decay (toParts start) part ≠ 0 := by
    by_contra! still
    refine steep ?_
    have zero : toParts (gradient (jointLoss decay) start) = 0 := funext still
    rw [← fromParts_toParts (gradient (jointLoss decay) start), zero]
    rfl
  rw [zero_pow two_ne_zero, zero_mul]
  exact sum_pos' (fun _ _ => by positivity) ⟨part, mem_univ _, by positivity⟩

/-- **Some network below `rightLevel` is no critical point.** On the straight way from a cheap
network to the one without weights the loss climbs, and it does so before it reaches the level. -/
lemma exists_low_slope : ∃ weights : AllWeights (Fin 97) (Fin 97),
    jointLoss (1 / 100) weights < rightLevel (1 / 100) ∧
      gradient (jointLoss (1 / 100)) weights ≠ 0 := by
  obtain ⟨start, near⟩ := exists_low_start
  have low := near.trans_lt below_rightLevel
  let value (scale : ℝ) : ℝ := jointLoss (1 / 100) (scale • start)
  have slope (scale : ℝ) : HasDerivAt value _ scale := hasDerivAt_scaled (1 / 100) start scale
  have continuous : Continuous value :=
    continuous_iff_continuousAt.mpr fun scale => (slope scale).continuousAt
  have none : rightLevel (1 / 100) ≤ value 0 := by
    have : value 0 = 903264 / 2 := by
      simp only [value, zero_smul, jointLoss_zero]
    rw [this]
    unfold rightLevel
    linarith [cheapestSquare_mem.2]
  obtain ⟨last, ⟨⟨last_nonneg, last_le⟩, high⟩, greatest⟩ := (isCompact_Icc.inter_right
    (isClosed_le continuous_const continuous)).exists_isGreatest
      (s := Set.Icc (0 : ℝ) 1 ∩ {scale | rightLevel (1 / 100) ≤ value scale})
        ⟨0, ⟨le_rfl, zero_le_one⟩, none⟩
  have one : value 1 < rightLevel (1 / 100) := by simpa only [value, one_smul] using low
  have high' : rightLevel (1 / 100) ≤ value last := high
  have short : last < 1 := lt_of_le_of_ne last_le fun same => by
    rw [same] at high'
    exact one.not_ge high'
  obtain ⟨middle, ⟨after, early⟩, steep⟩ := exists_hasDerivAt_eq_slope value _ short
    continuous.continuousOn fun scale _ => slope scale
  refine ⟨middle • start, not_le.mp fun above => ?_, fun flat => ?_⟩
  · exact after.not_ge (greatest ⟨⟨last_nonneg.trans after.le, early.le⟩, above⟩)
  · rw [flat, inner_zero_left, eq_comm, div_eq_zero_iff] at steep
    rcases steep with same | same <;> linarith

/-- **Adam keeps all answers right for as many updates as one likes**, on all questions and without
weight decay in the update, from some start whose loss is below `rightLevel` and not at rest.

**What it does not say**: how small the rate has to be. It depends on the number of updates. -/
theorem adam_run_right : ∃ start : AllWeights (Fin 97) (Fin 97),
    gradient (jointLoss (1 / 100)) start ≠ 0 ∧ ∀ last : ℕ, ∃ rate > (0 : ℝ), ∀ step ≤ last,
      ∀ question, PicksFirst (fromParts (scheduledAdamRun (fun _ => rate) (fun _ => 0) (9 / 10)
        (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100)) (toParts start) step).params)
          question (answer question) := by
  obtain ⟨start, low, steep⟩ := exists_low_slope
  refine ⟨start, steep, fun last => ?_⟩
  obtain ⟨largest, largest_pos, falls⟩ := adam_run_falls (decay := 1 / 100) (wear := 0)
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (little_of_slope (by norm_num) steep) last
  exact ⟨largest, largest_pos, fun step early =>
    (falls largest largest_pos le_rfl step early).2 (by norm_num) low⟩

end Transformer.TwoBases.SelfFound
