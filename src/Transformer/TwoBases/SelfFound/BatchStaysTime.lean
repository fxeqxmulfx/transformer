module

public import Transformer.TwoBases.SelfFound.BatchStaysLow

/-!
# One rate for batches, and for how long

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `triple_windows` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for how batches are drawn.

`drawn_run_stays_low` has the numbers apart. Here they are put into one rate and one time. The time
of a run is the sum of its rates: with it one compares runs of different rates.

* `batchRate count bend steep rise`: a rate for batches of `count` questions, from bounds of the
  bend and of the slopes that a batch can see, and from how far the loss may rise.
* `batchTime count bend`: a time, `3613056 * count / bend`, which does not depend on the rates.
* `drawn_run_for_a_time`: with rates of at most `batchRate` the loss is at most `rise` above that of
  the start at each step up to this time, with probability at least `1 - exp (-count / 2)`.
* `sum_rates_le_batchTime`: the first `3613056 * count ^ 2` steps at such rates are within the time.

Smaller rates do not need more luck: they take more steps for the same time, and the noise of these
steps cancels better. `BatchStaysAny` has this for any start, and `BatchStaysRight` near the floor
of the loss.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ}
  {decay upper mean error bend steep rise : ℝ}

/-- **A rate for batches of `count` questions**: it is small beside the bend `bend` of the loss, and
beside the size `steep` of the slopes and how far the loss may rise. -/
noncomputable def batchRate (count : ℕ) (bend steep rise : ℝ) : ℝ :=
  min (1 / (bend * count)) (rise / (2 * steep ^ 2))

/-- **A time for batches of `count` questions**, to be compared with a sum of rates. The number is
four times that of all questions. -/
noncomputable def batchTime (count : ℕ) (bend : ℝ) : ℝ := 3613056 * count / bend

lemma batchRate_pos (count_pos : 0 < count) (bend_pos : 0 < bend) (steep_pos : 0 < steep)
    (rise_pos : 0 < rise) : 0 < batchRate count bend steep rise := by
  have : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  exact lt_min (by positivity) (by positivity)

/-- **This time is long in steps**: the first `3613056 * count ^ 2` are within it. -/
lemma sum_rates_le_batchTime (count_pos : 0 < count) (bend_pos : 0 < bend) {rates : ℕ → ℝ}
    {last : ℕ} (last_le : last ≤ 3613056 * count ^ 2)
    (rates_le : ∀ time < last, rates time ≤ batchRate count bend steep rise) :
    ∑ time ∈ range last, rates time ≤ batchTime count bend := by
  have count_pos' : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  calc _ ≤ ∑ _time ∈ range last, 1 / (bend * count) := sum_le_sum fun time member =>
        (rates_le time (mem_range.mp member)).trans (min_le_left _ _)
    _ = last * (1 / (bend * count)) := by rw [sum_const, card_range, nsmul_eq_mul]
    _ ≤ (3613056 * count ^ 2 : ℕ) * (1 / (bend * count)) := by gcongr
    _ = _ := by
        unfold batchTime
        push_cast
        field_simp

/-- What such a rate and such a time leave to the exponent of `drawn_run_stays_low`. -/
lemma half_count_le {noise rate : ℝ} (count_pos : 0 < count) (bend_pos : 0 < bend)
    (steep_pos : 0 < steep) (rate_pos : 0 < rate) (noise_le : 4 * 903264 * noise ≤ steep ^ 2)
    (room : 2 * rate * steep ^ 2 ≤ rise) :
    count / 2 ≤ sharpness count rate steep *
      (rise - bend * noise / count * (rate * batchTime count bend)) := by
  have count_pos' : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  have cost : bend * noise / count * (rate * batchTime count bend) ≤ rate * steep ^ 2 := by
    calc _ = rate * (4 * 903264 * noise) := by
          unfold batchTime
          field_simp
          ring
      _ ≤ _ := by gcongr
  have left : rate * steep ^ 2 ≤ rise - bend * noise / count * (rate * batchTime count bend) := by
    linarith
  calc (count / 2 : ℝ) = sharpness count rate steep * (rate * steep ^ 2) := by
        unfold sharpness
        field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left left (by unfold sharpness; positivity)

/-- **With drawn batches and small rates the loss rises little for some time**, with probability at
least `1 - exp (-count / 2)`. No rate is above `batchRate`, and all of them add up to at most
`batchTime`. The bounds hold wherever the loss is at most `upper`, which is `2 * rise` or more above
the loss at the start.

**What it does not say**: that the loss falls. -/
theorem drawn_run_for_a_time (decay_pos : 0 < decay) (count_pos : 0 < count) (upper_pos : 0 < upper)
    (bends : BendsAtMost (jointLoss decay : AllWeights k l → ℝ) upper bend) (bend_pos : 0 < bend)
    (bounds : ∀ weights : AllWeights k l, jointLoss decay weights ≤ upper →
      jointError weights ≤ error ∧ ∃ (_ : DecidableEq k) (_ : DecidableEq l),
        meanStretch weights ≤ mean)
    (rise_pos : 0 < rise) {start : AllWeights k l}
    (below : jointLoss decay start + 2 * rise ≤ upper) {rates : ℕ → ℝ} {last : ℕ}
    (rates_mem : ∀ time < last, 0 ≤ rates time ∧
      rates time ≤ batchRate count bend (steepest decay mean error upper) rise)
    (short : ∑ time ∈ range last, rates time ≤ batchTime count bend) :
    1 - ENNReal.ofReal (Real.exp (-(count / 2))) ≤ drawsLaw Question count {draws | ∀ time ≤ last,
      jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤
        jointLoss decay start + rise} := by
  have count_pos' : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  have steep_pos : 0 < steepest decay mean error upper := steepest_pos decay_pos upper_pos
  have rate_pos := batchRate_pos count_pos bend_pos steep_pos rise_pos
  set rate := batchRate count bend (steepest decay mean error upper) rise with rate_eq
  have slow : rate * bend * count ≤ 1 := by
    rw [mul_assoc, ← le_div_iff₀ (by positivity)]
    exact min_le_left _ _
  have room : 2 * rate * steepest decay mean error upper ^ 2 ≤ rise := by
    rw [mul_right_comm, mul_comm, ← le_div_iff₀ (by positivity)]
    exact min_le_right _ _
  have squares : ∑ time ∈ range last, rates time ^ 2 ≤ rate * batchTime count bend := by
    calc _ ≤ ∑ time ∈ range last, rate * rates time := sum_le_sum fun time member => by
          have := rates_mem time (mem_range.mp member)
          rw [sq]
          exact mul_le_mul_of_nonneg_right this.2 this.1
      _ = rate * ∑ time ∈ range last, rates time := (mul_sum _ _ _).symm
      _ ≤ _ := mul_le_mul_of_nonneg_left short rate_pos.le
  have h := drawn_run_stays_low (level := jointLoss decay start + rise) decay_pos count_pos
    upper_pos bends bend_pos bounds rate_pos slow (room.trans (by linarith)) rates_mem squares start
  rw [add_sub_cancel_left] at h
  exact (tsub_le_tsub_left (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr (neg_le_neg
    (half_count_le count_pos bend_pos steep_pos rate_pos (noiseBound_le_steepest _ _ _ _)
      room)))) 1).trans h

end Transformer.TwoBases.SelfFound
