module

public import Transformer.TwoBases.SelfFound.BatchSurely

/-!
# From any start no luck is needed for some steps

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `triple_windows` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for how batches are drawn.

* `drawn_run_rises_little_surely`: for a weight decay of at most `3 / 4`, and rates that add up to
  at most `4516320` times `drawnRate`, the loss is at most `rise` above that of the start for every
  sequence of batches.

So the probability of `drawn_run_rises_little` is not needed for the first `4516320` steps. That
theorem is about `3613056 * count ^ 2` steps or more, which is longer as soon as a batch has two
questions. There the noise of the batches cancels in the mean, which a proof by lengths does not
see.

**What this does not say**: that luck is needed after that. `4516320` is what this proof gives.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ}

/-- The numbers of `drawnRate` in `stays_low_surely`. With `mean` for the bound of the mean squared
stretch the bend is at most `7 * mean ^ 5`, and `400 ≤ mean` since no loss is below `lossFloor`. -/
lemma reach_fits {decay rise loss time : ℝ} (decay_pos : 0 < decay)
    (decay_le : decay ≤ 3 / 4) (rise_pos : 0 < rise) (loss_nonneg : 0 ≤ loss)
    (floor : lossFloor decay ≤ loss) (time_nonneg : 0 ≤ time)
    (time_le : time ≤ 4516320 * drawnRate count decay loss rise) {upper mean : ℝ}
    (upper_eq : upper = loss + 2 * rise) (mean_eq : mean = upper / (3 * decay)) {reach : ℝ}
    (reach_eq : reach = time * (903264 * slopeBound mean upper + √(2 * decay * upper))) :
    √(2 * startBend decay upper * (loss - 0)) * reach + startBend decay upper / 2 * reach ^ 2 ≤
      rise := by
  have upper_pos : 0 < upper := by linarith
  have upper_is : upper = 3 * decay * mean := by
    rw [mean_eq]
    field_simp
  have mean_ge : 400 ≤ mean := by
    rw [mean_eq, le_div_iff₀ (by positivity)]
    unfold lossFloor at floor
    nlinarith [cheapestSquare_mem.1]
  have mean_pos : 0 < mean := by linarith
  have bend_pos := startBend_pos decay_pos upper_pos.le
  have bend_le : startBend decay upper ≤ 7 * mean ^ 5 := by
    have root : √(2 * upper) ≤ mean := by
      refine Real.sqrt_le_iff.mpr ⟨mean_pos.le, ?_⟩
      rw [upper_is]
      nlinarith
    have middle : 5 * √(2 * upper) * mean ^ 2 ≤ 5 * mean ^ 3 := by
      calc _ ≤ 5 * mean * mean ^ 2 := by gcongr
        _ = _ := by ring
    have cube : (400 : ℝ) ^ 3 ≤ mean ^ 3 := by gcongr
    have fifth : 400 ^ 2 * mean ^ 3 ≤ mean ^ 5 := by
      calc _ ≤ mean ^ 2 * mean ^ 3 := by gcongr
        _ = _ := by ring
    unfold startBend bendOf
    rw [← mean_eq]
    linarith
  have slope_sq : slopeBound mean upper ^ 2 = 12 * mean ^ 5 * upper :=
    Real.sq_sqrt (by positivity)
  have slope_pos : 0 < slopeBound mean upper := Real.sqrt_pos.mpr (by positivity)
  have drift_le : √(2 * decay * upper) ≤ slopeBound mean upper := by
    have fifth : (400 : ℝ) ^ 5 ≤ mean ^ 5 := by gcongr
    exact Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_right (by linarith) upper_pos.le)
  have rate_le : drawnRate count decay loss rise ≤
      rise / (2 * (2 * 903264 * slopeBound mean upper) ^ 2) := by
    rw [mean_eq, upper_eq]
    refine (min_le_right _ _).trans ?_
    have : 2 * 903264 * slopeBound ((loss + 2 * rise) / (3 * decay)) (loss + 2 * rise) ≤
        steepest decay ((loss + 2 * rise) / (3 * decay)) (loss + 2 * rise) (loss + 2 * rise) :=
      le_add_of_nonneg_right (Real.sqrt_nonneg _)
    rw [← upper_eq, ← mean_eq] at this ⊢
    gcongr
  set slope := slopeBound mean upper
  set bend := startBend decay upper
  have reach_le : reach ≤ 63 / 100 * rise / slope := by
    rw [reach_eq]
    calc _ ≤ 4516320 * (rise / (2 * (2 * 903264 * slope) ^ 2)) * (903264 * slope + slope) := by
          gcongr
          exact time_le.trans (by gcongr)
      _ = 4516320 * 903265 / (8 * 903264 ^ 2) * rise / slope := by
          field_simp
          ring
      _ ≤ _ := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (by norm_num) rise_pos.le)
          slope_pos.le
  have reach_nonneg : 0 ≤ reach := by
    rw [reach_eq]
    positivity
  have pull : √(2 * bend * (loss - 0)) ≤ 109 / 100 * slope := by
    refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
    calc _ ≤ 2 * (7 * mean ^ 5) * upper := by
          rw [sub_zero]
          gcongr
          linarith
      _ = 14 / 12 * slope ^ 2 := by
          rw [slope_sq]
          ring
      _ ≤ _ := by linarith [sq_nonneg slope]
  have one : √(2 * bend * (loss - 0)) * reach ≤ 109 / 100 * (63 / 100) * rise := by
    calc _ ≤ 109 / 100 * slope * (63 / 100 * rise / slope) := by gcongr
      _ = _ := by field_simp
  have two : bend / 2 * reach ^ 2 ≤ 15 / 100 * rise := by
    calc _ ≤ 7 * mean ^ 5 / 2 * (63 / 100 * rise / slope) ^ 2 := by gcongr
      _ = 7 / 24 * (63 / 100) ^ 2 * rise * (rise / upper) := by
          rw [div_pow, slope_sq]
          field_simp
          ring
      _ ≤ 7 / 24 * (63 / 100) ^ 2 * rise * 1 := by
          gcongr
          rw [div_le_one upper_pos]
          linarith
      _ ≤ _ := by linarith
  linarith

/-- **From any start the loss rises little for every sequence of batches**, as long as the rates add
up to at most `4516320` times `drawnRate`, five times the number of all questions. The weight decay
is at most `3 / 4`. Only the sum of the rates counts.

**What it does not say**: that the loss falls. -/
theorem drawn_run_rises_little_surely {decay rise : ℝ} (count_pos : 0 < count)
    (decay_pos : 0 < decay) (decay_le : decay ≤ 3 / 4) (rise_pos : 0 < rise)
    (start : AllWeights k l) {rates : ℕ → ℝ} {last : ℕ}
    (rates_nonneg : ∀ time < last, 0 ≤ rates time) (short : ∑ time ∈ range last, rates time ≤
      4516320 * drawnRate count decay (jointLoss decay start) rise)
    (draws : ℕ → Fin count → Question) : ∀ time ≤ last,
      jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤
        jointLoss decay start + rise := by
  classical
  have start_nonneg := jointLoss_nonneg decay_pos.le start
  have upper_pos : 0 < jointLoss decay start + 2 * rise := by linarith
  refine stays_low_surely decay_pos count_pos (bendsAtMost_startBend decay_pos _)
    (startBend_pos decay_pos upper_pos.le) (fun weights low =>
      ⟨(le_add_of_nonneg_right (by positivity)).trans low, inferInstance, inferInstance,
        meanStretch_le_of_low decay_pos low⟩)
    (fun weights => jointLoss_nonneg decay_pos.le weights) rates_nonneg le_rfl
    (reach_fits decay_pos decay_le rise_pos start_nonneg
      (lossFloor_le decay_pos.le decay_le start)
      (sum_nonneg fun time member => rates_nonneg time (mem_range.mp member)) short rfl rfl rfl)
    (by linarith) draws

/-- Batches of `2048` questions at the weight decay `1 / 100`, from
the network whose weights are all `1`, for `4516320` steps. -/
example := drawn_run_rises_little_surely (k := Fin 97) (l := Fin 97) (count := 2048)
  (decay := 1 / 100) (rise := 1) (by norm_num) (by norm_num) (by norm_num) one_pos
    (WithLp.toLp 2 fun _ => 1) (rates := fun _ => drawnRate 2048 (1 / 100)
      (jointLoss (1 / 100) (WithLp.toLp 2 fun _ => 1 : AllWeights (Fin 97) (Fin 97))) 1)
        (last := 4516320) (fun _ _ => (drawnRate_pos (by norm_num) (by norm_num)
          (jointLoss_nonneg (by norm_num) _) one_pos).le) (by simp)

end Transformer.TwoBases.SelfFound
