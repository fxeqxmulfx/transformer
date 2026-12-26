module

public import Transformer.CapriMilli.V3.ExistsNearby
public import Transformer.CapriMilli.V3.ExistsSilu
public import Transformer.CapriMilli.V3.StaysRates

/-!
# A training that keeps all right answers, for a small decay

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`. The arithmetic is real, and every
update sees all seen triples.

`exists_start_stays_right`: the weights of `ExistsSilu`, written by hand, answer all `903264`
triples with SiLU. Trained from there with a decay so small that their whole penalty is at most `1`,
the network keeps the answers of all seen triples, which may be all there are. The one exception is
an offset or a gain that has passed a chosen bound, and this cannot come before the rates have added
up to a chosen number.

It is also a case in which the condition of `activationRun_right_while_penalty` holds after every
update `first`, and not only at the start. The start meets even the condition of
`activationRun_keeps_right`, so the older theorem would keep these answers as well. No case is known
here of a start that fails the condition and a later update that meets it, which would need a proof
that a training lowers the loss far enough.

The decay has no computed bound, so the `0.01` of the seeds is not covered: it asks for weights
below `100` in size, and no bound of these is known. The start is right already, so nothing is said
of how a training finds right answers.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.AdamW (native_original_direction_ceiling)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.FlatSpectrum.Training (adamPenalty adamPenalty_le)
open Grokking.Protocol.AdamConvergence
open Landscape.Neural (analyticAt_silu silu)

/-- **The penalty of given weights is small when the decay is**: at most `1` for every decay below
`1 / (2 (count + 1) (size + 1)²)`, for `count` weights of which the largest has the size `size`. -/
theorem decayedPenalty_le_one {shape : Shape} (weights : Weights (divisionShape shape)) {decay : ℝ}
    (decay_pos : 0 < decay)
    (decay_lt : decay * (2 * (Fintype.card (Coordinate (divisionShape shape)) + 1) *
      (‖weights‖ + 1) ^ 2) < 1) : decayedPenalty decay weights ≤ 1 := by
  set count : ℝ := (Fintype.card (Coordinate (divisionShape shape)) : ℝ)
  have count_nonneg : 0 ≤ count := Nat.cast_nonneg _
  have size_nonneg := norm_nonneg weights
  have scaled : decay * (‖weights‖ + 1) ^ 2 * (count + 1) < 1 / 2 := by linarith
  have square_nonneg : 0 ≤ decay * (‖weights‖ + 1) ^ 2 := by positivity
  have square_lt : decay * (‖weights‖ + 1) ^ 2 < 1 / 2 := by nlinarith
  have each (coordinate : Coordinate (divisionShape shape)) :
      (if decays coordinate then adamPenalty decay (weights coordinate) else 0) ≤
        2 * (decay * (‖weights‖ + 1) ^ 2) := by
    split_ifs
    · have entry_le : |weights coordinate| ≤ ‖weights‖ + 1 :=
        (norm_le_pi_norm weights coordinate).trans (by linarith)
      set entry := |weights coordinate| with entry_def
      have entry_nonneg : 0 ≤ entry := abs_nonneg _
      have product_le : decay * entry ^ 2 ≤ decay * (‖weights‖ + 1) ^ 2 := by gcongr
      have linear_le : decay * entry ≤ decay * (‖weights‖ + 1) ^ 2 := by
        refine mul_le_mul_of_nonneg_left (entry_le.trans ?_) decay_pos.le
        nlinarith
      have inside : decay * entry < 1 := by linarith
      refine (adamPenalty_le decay_pos inside).trans ?_
      rw [← sq_abs, ← entry_def]
      have cubic : decay ^ 2 * entry ^ 3 / (1 - decay * entry) ≤ decay * entry ^ 2 := by
        rw [div_le_iff₀ (by linarith)]
        nlinarith [mul_nonneg decay_pos.le (sq_nonneg entry)]
      linarith
    · linarith
  refine (Finset.sum_le_card_nsmul _ _ _ fun coordinate _ => each coordinate).trans ?_
  rw [Finset.card_univ, nsmul_eq_mul]
  change count * _ ≤ 1
  nlinarith

/-- **From some start a training keeps all its seen triples right, and these may be all `903264`.**
The network, `β` and `ε` are those of the ten seeds. The decay is any below some bound, the schedule
any with small rates; neither bound is computed. Then for any two updates `first ≤ later`

* the loss after `first` and `ε` times the fall of the penalty from `first` to `later` are together
  at most `3 · 10⁻⁸`, where `log 2 / N` is at least `7.6 · 10⁻⁷`, and all seen triples are right
  after `later`; or
* the rates up to `later` have added up to more than `total`, and an offset or a gain has passed
  `1 + 1.7 total`.

The start is written by hand and answers everything right already. -/
theorem exists_start_stays_right : ∃ start : Weights trainedShape,
    (∀ band, start (.offset band) = 0) ∧ (∀ block head, start (.gain block head) = 1) ∧
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ (seen : Finset Question)
      (total : ℝ), ∃ rateBound > 0, ∀ rates : ℕ → ℝ,
        (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
        let run := scheduledAdamRun rates (coordinateDecay decay decays) (9 / 10) (49 / 50)
          (1 / 10 ^ 8) (fun _ => programFieldWith (shape := trainedShape) silu seen) start
        ∀ first later, first ≤ later →
          (total < ∑ past ∈ Finset.range later, rates (past + 1) ∧
            ∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
              1 + 17 / 10 * total < |(run past).params coordinate|) ∨
          meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run first).params) +
            1 / 10 ^ 8 * (decayedPenalty (shape := trainedShape) decay (run first).params -
              decayedPenalty (shape := trainedShape) decay (run later).params) ≤ 3 / 10 ^ 8 ∧
          ∀ question ∈ seen,
            LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  have tiny : 96 * Real.exp (-32) < 1 / 10 ^ 8 := by
    have large : (5 / 2 : ℝ) ^ 32 ≤ Real.exp 32 := by
      rw [show (32 : ℝ) = (32 : ℕ) * 1 by norm_num, Real.exp_natCast_mul]
      exact pow_le_pow_left₀ (by norm_num) (by linarith [Real.exp_one_gt_d9]) _
    rw [Real.exp_neg, ← div_eq_mul_inv, div_lt_iff₀ (Real.exp_pos _)]
    norm_num at large ⊢
    linarith
  obtain ⟨start, offsets, gains, loss_le⟩ := exists_seed_weights_loss tiny
  refine ⟨start, offsets, gains, 1 / (2 * (Fintype.card (Coordinate trainedShape) + 1) *
    (‖start‖ + 1) ^ 2), by positivity, fun decay decay_pos decay_lt seen total => ?_⟩
  have scaled := (lt_div_iff₀ (by positivity)).1 decay_lt
  have penalty_le := decayedPenalty_le_one (shape := trainedShape) start decay_pos scaled
  have inside_start : decay * ‖start‖ < 1 := by
    have count_nonneg : (0 : ℝ) ≤ Fintype.card (Coordinate trainedShape) := Nat.cast_nonneg _
    refine lt_of_le_of_lt (mul_le_mul_of_nonneg_left ?_ decay_pos.le) scaled
    nlinarith [norm_nonneg start, mul_nonneg count_nonneg (sq_nonneg (‖start‖ + 1))]
  obtain ⟨keepRate, keepRate_pos, rises⟩ := activationRun_loss_le (shape := trainedShape)
    analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8)
    (margin := 1 / 10 ^ 8) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    decay_pos inside_start (1 + 17 / 10 * total) (by norm_num)
  obtain ⟨boxRate, boxRate_pos, inside⟩ := exists_rateBound_inside (decays := decays)
    (analyticAt_meanLossWith (shape := trainedShape) analyticAt_silu seen)
    (locallyLipschitz_offsetDamping (analyticAt_meanLossWith analyticAt_silu seen))
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) decay_pos inside_start (1 + 17 / 10 * total)
  refine ⟨min keepRate boxRate, lt_min keepRate_pos boxRate_pos, fun rates rates_mem => ?_⟩
  intro run
  have path := isMinibatchPath_scheduledAdamRun rates (coordinateDecay decay decays) (9 / 10)
    (49 / 50) (1 / 10 ^ 8) (fun _ => programFieldWith (shape := trainedShape) silu seen) start
  have near (coordinate : Coordinate trainedShape) (_ : decays coordinate) :
      |start coordinate| ≤ ‖start‖ := norm_le_pi_norm start coordinate
  have bounds (later : ℕ) (free : ∀ past ≤ later, ∀ coordinate, ¬ decays coordinate →
      |(run past).params coordinate| ≤ 1 + 17 / 10 * total) :
      0 ≤ decayedPenalty (shape := trainedShape) decay (run later).params ∧
        meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run later).params) +
          1 / 10 ^ 8 * decayedPenalty (shape := trainedShape) decay (run later).params ≤
            3 / 10 ^ 8 := by
    have within := inside rates (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans
      (min_le_right _ _)⟩) _ path near later free
    have loss_later := (rises rates (fun update => ⟨(rates_mem update).1,
      (rates_mem update).2.trans (min_le_left _ _)⟩) _ path near 0 later
        (Nat.zero_le _)).resolve_left fun ⟨past, before, coordinate, undecayed, passes⟩ =>
          (free past before coordinate undecayed).not_gt passes
    refine ⟨Finset.sum_nonneg fun coordinate _ => ?_, ?_⟩
    · split_ifs with decayed
      exacts [adamPenalty_nonneg decay_pos (within coordinate decayed), le_rfl]
    · have loss_start := loss_le seen
      change meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run later).params) ≤
        meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 start) + 1 / 10 ^ 8 *
          (decayedPenalty (shape := trainedShape) decay start -
            decayedPenalty (shape := trainedShape) decay (run later).params) + 1 / 10 ^ 8
        at loss_later
      linarith
  intro first later after
  refine or_iff_not_imp_left.2 fun remains => ?_
  have free : ∀ past ≤ later, ∀ coordinate, ¬ decays coordinate →
      |(run past).params coordinate| ≤ 1 + 17 / 10 * total := by
    rcases le_or_gt (∑ past ∈ Finset.range later, rates (past + 1)) total with short | long
    · exact abs_undecayed_le path (fun update => (rates_mem update).1)
        (fun coordinate step => (native_original_direction_ceiling _ _ (step + 1) (by norm_num)
          (Nat.succ_pos step)).le) (fun coordinate undecayed => by
            change |start coordinate| ≤ 1
            cases coordinate with
            | offset band => rw [offsets]; norm_num
            | gain block head => rw [gains, abs_one]
            | _ => exact absurd rfl undecayed) short
    · push Not at remains
      exact fun past before coordinate undecayed =>
        remains long past before coordinate (by simpa using undecayed)
  obtain ⟨penalty_nonneg, later_le⟩ := bounds later free
  have first_le := (bounds first fun past before => free past (before.trans after)).2
  refine ⟨by linarith, ?_⟩
  rcases seen.eq_empty_or_nonempty with rfl | nonempty
  · exact fun question member => absurd member (Finset.notMem_empty question)
  have threshold := threshold_le nonempty
  have := Real.log_two_gt_d9
  refine DirichletClocks.forall_correct_of_mean_lt seen
    (questionLogitsWith (shape := trainedShape) silu (run later).params)
    (fun question => residueToken (answer question)) (lt_of_le_of_lt (b := 3 / 10 ^ 8) ?_ ?_)
  · change meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run later).params) ≤ _
    linarith
  · refine lt_of_lt_of_le ?_ threshold
    norm_num at this ⊢
    linarith

/-! The witness of `decayedPenalty_le_one`: the checkpoint `summandRow` with the decay `10⁻⁷`. -/

example := decayedPenalty_le_one (shape := trainedShape) (summandRow ((0, 1), 5))
  (decay := 1 / 10 ^ 7) (by norm_num) (by
    have size_le : ‖summandRow ((0, 1), 5)‖ ≤ 1 :=
      (pi_norm_le_iff_of_nonneg zero_le_one).2 (abs_summandRow_le _)
    rw [card_coordinate_trained]
    nlinarith [norm_nonneg (summandRow ((0, 1), 5))])

end Transformer.CapriMilli.V3
