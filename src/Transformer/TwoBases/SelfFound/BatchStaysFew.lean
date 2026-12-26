module

public import Transformer.TwoBases.SelfFound.BatchStaysLow

/-!
# One rate for batches, and four times the square of the batch many steps

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, for the batches.

`drawn_run_stays_low` has the numbers apart. Here they are put into one rate.

* `batchRate count bend steep rise`: a rate for batches of `count` questions, from bounds of the
  bend and of the slopes that a batch can see, and from how far the loss may rise.
* `drawn_run_few_steps`: with rates of at most this one the loss is at each of the first
  `4 * count ^ 2` steps at most `rise` above that of the start, with probability at least
  `1 - exp (-count / 2)`.

For batches of `2048` questions these are `16777216` steps and the probability `1 - exp (-1024)`.
`BatchStaysAny` has this for any start, and `BatchStaysRight` near the floor of the loss.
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

lemma batchRate_pos (count_pos : 0 < count) (bend_pos : 0 < bend) (steep_pos : 0 < steep)
    (rise_pos : 0 < rise) : 0 < batchRate count bend steep rise := by
  have : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  exact lt_min (by positivity) (by positivity)

/-- What such a rate leaves to the exponent of `drawn_run_stays_low`. -/
lemma half_count_le {noise rate steps : ℝ} (count_pos : 0 < count) (bend_pos : 0 < bend)
    (steep_pos : 0 < steep) (rate_pos : 0 < rate) (noise_nonneg : 0 ≤ noise)
    (noise_le : 4 * noise ≤ steep ^ 2) (slow : rate * bend * count ≤ 1)
    (room : 2 * rate * steep ^ 2 ≤ rise) (steps_le : steps ≤ 4 * count ^ 2) :
    count / 2 ≤ sharpness count rate steep *
      (rise - bend * noise / count * (steps * rate ^ 2)) := by
  have count_pos' : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  have cost : bend * noise / count * (steps * rate ^ 2) ≤ rate * steep ^ 2 := by
    calc _ ≤ bend * noise / count * (4 * count ^ 2 * rate ^ 2) := by gcongr
      _ = rate * bend * count * (rate * (4 * noise)) := by field_simp
      _ ≤ 1 * (rate * steep ^ 2) := by gcongr
      _ = _ := one_mul _
  have left : rate * steep ^ 2 ≤ rise - bend * noise / count * (steps * rate ^ 2) := by linarith
  calc (count / 2 : ℝ) = sharpness count rate steep * (rate * steep ^ 2) := by
        unfold sharpness
        field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left left (by unfold sharpness; positivity)

/-- **With drawn batches and one small rate the loss rises little for `4 * count ^ 2` steps**, with
probability at least `1 - exp (-count / 2)`. The bounds hold wherever the loss is at most `upper`,
which is `2 * rise` or more above the loss at the start.

**What it does not say**: that the loss falls. -/
theorem drawn_run_few_steps (decay_pos : 0 < decay) (count_pos : 0 < count) (upper_pos : 0 < upper)
    (bends : BendsAtMost (jointLoss decay : AllWeights k l → ℝ) upper bend) (bend_pos : 0 < bend)
    (bounds : ∀ weights : AllWeights k l, jointLoss decay weights ≤ upper →
      jointError weights ≤ error ∧ ∃ (_ : DecidableEq k) (_ : DecidableEq l),
        meanStretch weights ≤ mean)
    (rise_pos : 0 < rise) {start : AllWeights k l}
    (below : jointLoss decay start + 2 * rise ≤ upper) {rates : ℕ → ℝ} {last : ℕ}
    (last_le : last ≤ 4 * count ^ 2) (rates_mem : ∀ time < last, 0 ≤ rates time ∧
      rates time ≤ batchRate count bend (steepest decay mean error upper) rise) :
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
  have squares : ∑ time ∈ range last, rates time ^ 2 ≤ last * rate ^ 2 := by
    refine (sum_le_card_nsmul _ _ (rate ^ 2) fun time member => ?_).trans_eq (by
      rw [card_range, nsmul_eq_mul])
    have := rates_mem time (mem_range.mp member)
    exact pow_le_pow_left₀ this.1 this.2 2
  have h := drawn_run_stays_low (level := jointLoss decay start + rise) decay_pos count_pos
    upper_pos bends bend_pos bounds rate_pos slow (room.trans (by linarith)) rates_mem squares start
  rw [add_sub_cancel_left] at h
  exact (tsub_le_tsub_left (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr (neg_le_neg
    (half_count_le count_pos bend_pos steep_pos rate_pos (noiseBound_nonneg _ _)
      (noiseBound_le_steepest _ _ _ _) slow room (by exact_mod_cast last_le))))) 1).trans h

end Transformer.TwoBases.SelfFound
