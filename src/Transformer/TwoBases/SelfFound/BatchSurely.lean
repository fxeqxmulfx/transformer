module

public import Transformer.TwoBases.SelfFound.BatchStaysAny
public import Transformer.TwoBases.SelfFound.JointCostLevel

/-!
# For how long no luck is needed when batches are drawn

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `triple_windows` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for how batches are drawn.

`drawn_run_rises_little` has a probability. At its small rates a run cannot go far in a short time,
whatever the batches are, and then nothing is left to luck.

* `stays_low_surely`: the time times the largest slope that a batch can see bounds how far the run
  gets from its start, and this and the bend bound the loss, for every sequence of batches.

`BatchSurelyStart` puts in the numbers of `drawn_run_rises_little`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ}

/-- **The loss stays low for every sequence of batches, by lengths alone.** The sum of the rates
times the largest slope that a batch can see is at most `reach`. The loss is never below `floor`,
so its gradient at the start is at most the root that `fits` has. -/
theorem stays_low_surely {decay upper mean error bend reach rise floor : ℝ} (decay_pos : 0 < decay)
    (count_pos : 0 < count) (bends : BendsAtMost (jointLoss decay : AllWeights k l → ℝ) upper bend)
    (bend_pos : 0 < bend) (bounds : ∀ weights : AllWeights k l, jointLoss decay weights ≤ upper →
      jointError weights ≤ error ∧ ∃ (_ : DecidableEq k) (_ : DecidableEq l),
        meanStretch weights ≤ mean)
    (floor_le : ∀ weights : AllWeights k l, floor ≤ jointLoss decay weights)
    {start : AllWeights k l} {rates : ℕ → ℝ} {last : ℕ} (rates_nonneg : ∀ time < last,
      0 ≤ rates time) (short : (∑ time ∈ range last, rates time) *
        (903264 * slopeBound mean error + √(2 * decay * upper)) ≤ reach)
    (fits : √(2 * bend * (jointLoss decay start - floor)) * reach + bend / 2 * reach ^ 2 ≤ rise)
    (inside : jointLoss decay start + rise ≤ upper) (draws : ℕ → Fin count → Question) :
    ∀ time ≤ last, jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤
      jointLoss decay start + rise := by
  set steep := 903264 * slopeBound mean error + √(2 * decay * upper)
  have steep_nonneg : 0 ≤ steep := by
    have : 0 ≤ slopeBound mean error := Real.sqrt_nonneg _
    positivity
  have times_nonneg : 0 ≤ ∑ time ∈ range last, rates time :=
    sum_nonneg fun time member => rates_nonneg time (mem_range.mp member)
  have reach_nonneg : 0 ≤ reach := (mul_nonneg times_nonneg steep_nonneg).trans short
  have rise_nonneg : 0 ≤ rise := le_trans (by positivity) fits
  have start_low : jointLoss decay start ≤ upper := by linarith
  have slope : ‖gradient (jointLoss decay) start‖ ≤
      √(2 * bend * (jointLoss decay start - floor)) :=
    Real.le_sqrt_of_sq_le (norm_gradient_sq_le_of_level (analyticOnNhd_jointLoss decay).contDiff
      bends bend_pos start_low floor_le)
  have close (time : ℕ) (early : time ≤ last) :
      ‖drawnRun (batchStep decay rates) start draws time - start‖ ≤
        (∑ past ∈ range time, rates past) * steep ∧
      jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤
        jointLoss decay start + rise := by
    induction time with
    | zero => simp [drawnRun, rise_nonneg]
    | succ time previous =>
      obtain ⟨near, low⟩ := previous (by omega)
      set here := drawnRun (batchStep decay rates) start draws time
      obtain ⟨errs, _, _, stretched⟩ := bounds here (low.trans inside)
      have decayed : decay * ‖here‖ ≤ √(2 * decay * upper) := by
        refine Real.le_sqrt_of_sq_le ?_
        have error_nonneg := jointError_nonneg here
        have below : jointError here + decay / 2 * ‖here‖ ^ 2 ≤ upper := low.trans inside
        have := mul_le_mul_of_nonneg_left (show decay / 2 * ‖here‖ ^ 2 ≤ upper by linarith)
          (show 0 ≤ 2 * decay by linarith)
        linarith
      have seen : ‖batchSlope decay here (draws time)‖ ≤ steep :=
        (norm_batchSlope_le stretched errs count_pos decay_pos.le _).trans (by linarith)
      have rate_nonneg := rates_nonneg time (by omega)
      set next := drawnRun (batchStep decay rates) start draws (time + 1)
      have moved : ‖next - start‖ ≤ (∑ past ∈ range (time + 1), rates past) * steep := by
        have same : next - start =
            (here - start) - rates time • batchSlope decay here (draws time) := by
          simp only [next, drawnRun, batchStep, here]
          abel
        rw [same, sum_range_succ, add_mul]
        refine (norm_sub_le _ _).trans (add_le_add near ?_)
        rw [norm_smul, Real.norm_of_nonneg rate_nonneg]
        gcongr
      refine ⟨moved, ?_⟩
      have far : ‖next - start‖ ≤ reach := (moved.trans (mul_le_mul_of_nonneg_right
        (sum_le_sum_of_subset_of_nonneg (range_subset_range.mpr early) fun past member _ =>
          rates_nonneg past (mem_range.mp member)) steep_nonneg)).trans short
      have first : inner ℝ (gradient (jointLoss decay) start) (next - start) ≤
          √(2 * bend * (jointLoss decay start - floor)) * reach :=
        (real_inner_le_norm _ _).trans (by gcongr)
      have second : bend / 2 * ‖next - start‖ ^ 2 ≤ bend / 2 * reach ^ 2 := by gcongr
      have h := add_le_of_level (analyticOnNhd_jointLoss decay).contDiff bends bend_pos start_low
        (change := next - start) (by linarith)
      rw [add_sub_cancel] at h
      linarith
  exact fun time early => (close time early).2

end Transformer.TwoBases.SelfFound
