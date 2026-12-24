module

public import Transformer.CapriMilli.Wide.JointRateSquares
public import Transformer.CapriMilli.Wide.JointRateStart

/-!
# A much wider Capri-Milli at one learning rate: the loss falls

`exists_unitBound_low_loss`: gradient descent on all weights of Capri-Milli v3 with one block and
one pass, on the full table. The matrix `Down` moves at the rate, every other weight at any pace
between `0` and `1` times the rate. From every good start (`RateStart`) the loss of all weights is
below `2 loss` after the same number of steps for all these starts and paces, if there are enough
units and the decay and the rate are small. How many units are enough does not depend on them.

The proof counts time in steps times the rate times the number `m` of units.
* The loss of all weights at the start is at most `level`, so in the time `t` no weight moves
  farther than `√(2 t level / m)` (`near_of_lowers`). With enough units the table, the attention and
  the features stay as they were at the start, up to `radius`.
* As long as the loss is not small, the last matrix alone lowers it at the speed
  `c / (A + B t)` or faster (`slope_of_near`). These numbers do not depend on `m`, and the sum over
  the time grows without a bound (`exists_time_of_descent`).
* The write of a question cannot rest on the wrong side, because then the loss of this question
  alone would exceed `903264 level`, which the sum of all losses never does.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; plain gradient descent on the full table is chosen here.
-/

@[expose] public section

open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Wide

/-- **The loss falls below `2 loss` from every good start**, with enough units, for every schedule
in which `Down` moves at the full rate. -/
theorem exists_unitBound_low_loss {heads bands : ℕ+}
    {activationBound size share radius spread level loss : ℝ}
    (bound_pos : 0 < activationBound) (size_pos : 0 < size) (share_pos : 0 < share)
    (radius_pos : 0 < radius) (spread_nonneg : 0 ≤ spread) (level_pos : 0 < level)
    (loss_pos : 0 < loss)
    (above : 96 * Real.exp (-restMargin oneScale size (channelsOf heads bands)) < loss)
    (below : 903264 * level < restMargin oneScale size (channelsOf heads bands)) :
    ∃ unitBound : ℕ, ∀ units : ℕ+, unitBound ≤ units → ∀ total : ℝ, 0 ≤ total →
      ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ last : ℕ,
      ∀ start : EuclideanSpace ℝ (Coordinate (divisionShape (widened heads bands units))),
      RateStart activationBound size share radius spread (WithLp.ofLp start) →
      decayedSquares (WithLp.ofLp start) ≤ total →
      meanLoss (shape := widened heads bands units) activationBound Finset.univ start + 1 ≤ level →
      ∀ pace : ℕ → Coordinate (divisionShape (widened heads bands units)) → ℝ,
      (∀ step < last, ∀ entry, pace step (lastEntry _ entry) = 1) →
      (∀ step coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1) →
      jointLoss (shape := widened heads bands units) activationBound decay (pacedRun (jointLoss
        (shape := widened heads bands units) activationBound decay) rate pace start last) <
          2 * loss := by
  have channels := channelsOf_pos heads bands
  have eps_pos := rowEps_pos
  have pull_pos := pullOf_pos oneScale_pos size_pos loss_pos
  set offset := slopeOffset activationBound spread (channelsOf heads bands) with offset_eq
  set growth := slopeGrowth activationBound level (channelsOf heads bands) with growth_eq
  have offset_pos : 0 < offset := by simp only [offset_eq, slopeOffset]; positivity
  have growth_pos : 0 < growth := by simp only [growth_eq, slopeGrowth]; positivity
  have speed_pos : 0 < slopeSpeed size share loss := by unfold slopeSpeed; positivity
  obtain ⟨time, time_pos, falls⟩ := exists_time_of_descent (level := level) offset_pos growth_pos
    speed_pos
  set long := time + 1 with long_eq
  have long_pos : 0 < long := by positivity
  set room := min 1 (radius ^ 2) with room_eq
  have room_pos : 0 < room := lt_min one_pos (by positivity)
  obtain ⟨unitBound, unitBound_ge⟩ := exists_nat_ge (2 * long * level / room)
  refine ⟨unitBound, fun units wide total total_nonneg => ?_⟩
  have count : (1 : ℝ) ≤ (units : ℕ) := by exact_mod_cast units.pos
  have count_pos : (0 : ℝ) < (units : ℕ) := one_pos.trans_le count
  have wide_real : 2 * long * level ≤ room * (units : ℕ) := by
    rw [← div_le_iff₀' room_pos]
    exact unitBound_ge.trans (by exact_mod_cast wide)
  set spent := 2 * spread + 4 * level * long with spent_eq
  set single := √share * pullOf oneScale size loss / (903264 * √(offset + growth * long))
    with single_eq
  have single_pos : 0 < single := by
    have := Real.sqrt_pos.2 share_pos
    have : 0 < √(offset + growth * long) := Real.sqrt_pos.2 (by positivity)
    positivity
  refine ⟨min (min loss 1 / (total + 1)) (single / (2 * √spent + 1)),
    lt_min (div_pos (lt_min loss_pos one_pos) (by positivity)) (by positivity),
    fun decay decay_pos decay_lt => ?_⟩
  have decay_total : decay * (total + 1) ≤ min loss 1 := by
    rw [← le_div_iff₀ (by positivity)]
    exact (decay_lt.trans_le (min_le_left _ _)).le
  have decay_spent : 2 * decay * √spent ≤ single := by
    have := (decay_lt.trans_le (min_le_right _ _)).le
    rw [le_div_iff₀ (by positivity)] at this
    linarith
  obtain ⟨rateBound, rateBound_pos, lowers⟩ := exists_rate_lowers (decayed := decays)
    (contDiff_jointLoss (shape := widened heads bands units) activationBound decay)
    (jointLoss_nonneg activationBound decay_pos.le) (half_pos decay_pos)
    (decay_mul_sq_le_jointLoss activationBound decay_pos.le) level 2
  refine ⟨min rateBound (1 / (units : ℕ)), lt_min rateBound_pos (by positivity),
    fun rate rate_pos rate_lt => ?_⟩
  set stride := (units : ℕ) * rate with stride_eq
  have stride_pos : 0 < stride := by positivity
  have stride_le : stride ≤ 1 := by
    have := (rate_lt.trans_le (min_le_right _ _)).le
    rwa [le_div_iff₀ count_pos, mul_comm] at this
  set last := ⌈time / stride⌉₊ with last_eq
  have last_ge : time ≤ last * stride := by
    rw [← div_le_iff₀ stride_pos]
    exact Nat.le_ceil _
  have last_le : last * stride ≤ long := by
    have := (Nat.ceil_lt_add_one (by positivity : 0 ≤ time / stride)).le
    have := mul_le_mul_of_nonneg_right this stride_pos.le
    rw [← last_eq, add_mul, div_mul_cancel₀ _ stride_pos.ne', one_mul] at this
    linarith
  refine ⟨last, fun start good bounded low pace own pace_mem => ?_⟩
  have split (point : EuclideanSpace ℝ (Coordinate (divisionShape (widened heads bands units)))) :
      jointLoss (shape := widened heads bands units) activationBound decay point =
        meanLoss (shape := widened heads bands units) activationBound Finset.univ point +
          decay / 2 * decayedSquares (WithLp.ofLp point) := rfl
  have start_le : jointLoss (shape := widened heads bands units) activationBound decay start ≤
      level := by
    rw [split]
    have := mul_le_mul_of_nonneg_left bounded decay_pos.le
    linarith [decay_total.trans (min_le_right _ _)]
  have brief : 2 * (last * rate) * level ≤ room := by
    refine le_of_mul_le_mul_right (le_trans ?_ wide_real) count_pos
    have := mul_le_mul_of_nonneg_right last_le level_pos.le
    rw [stride_eq] at this
    linarith
  obtain ⟨near, descends⟩ := near_of_lowers (decayed := decays)
    (jointLoss_nonneg activationBound decay_pos.le) rate_pos.le
    (lowers rate rate_pos.le (rate_lt.trans_le (min_le_left _ _))) pace_mem start_le good.undecayed
    (brief.trans (min_le_left _ _))
  set run := pacedRun (jointLoss (shape := widened heads bands units) activationBound decay) rate
    pace start with run_eq
  by_contra stays
  have later (step : ℕ) (before : step ≤ last) :
      2 * loss ≤
        jointLoss (shape := widened heads bands units) activationBound decay (run step) := by
    exact (not_lt.1 stays).trans (energy_le_of_descends (energy := fun step =>
      jointLoss (shape := widened heads bands units) activationBound decay (run step))
      (fun other inside => (le_add_of_nonneg_right (mul_nonneg (by positivity)
        (pacedSquares_nonneg (fun place => (pace_mem other place).1) _))).trans
          (descends other inside))
      before le_rfl)
  refine (jointLoss_nonneg activationBound decay_pos.le (run last)).not_gt
    (falls stride stride_pos (fun step => jointLoss (shape := widened heads bands units)
      activationBound decay (run step)) start_le last last_ge fun step before => ?_)
  obtain ⟨lower, close⟩ := near step before.le
  have elapsed : step * stride ≤ long :=
    (mul_le_mul_of_nonneg_right (by exact_mod_cast before.le) stride_pos.le).trans last_le
  have close_room : ‖run step - start‖ ^ 2 ≤ room := by
    refine close.trans (le_trans ?_ brief)
    have : (step : ℝ) ≤ last := by exact_mod_cast before.le
    gcongr
  have value := split (run step)
  have squares := decayedSquares_le (run step) start
  have light : decay / 2 * decayedSquares (WithLp.ofLp (run step)) ≤ loss := by
    have := mul_le_mul_of_nonneg_left (squares.trans (add_le_add
      (mul_le_mul_of_nonneg_left bounded zero_le_two)
      (mul_le_mul_of_nonneg_left (close_room.trans (min_le_left _ _)) zero_le_two)))
      (half_pos decay_pos).le
    linarith [decay_total.trans (min_le_left _ _)]
  have heavy : 0 ≤ decay / 2 * decayedSquares (WithLp.ofLp (run step)) :=
    mul_nonneg (by positivity) (decayedSquares_nonneg _)
  have width_pos : 0 < √(offset + growth * (step * stride)) := Real.sqrt_pos.2 (by positivity)
  have slope := slope_of_near bound_pos size_pos share_pos level_pos.le spread_nonneg loss_pos
    (time := step * stride) (by positivity) decay_pos.le above below good (point := run step)
    (abs_le_of_sq_le_sq' (close_room.trans (min_le_right _ _)) radius_pos.le).2
    (by
      rw [stride_eq]
      have := mul_le_mul_of_nonneg_left close count_pos.le
      linarith)
    (by linarith [later step before.le]) (by linarith) (by
      refine le_trans ?_ (decay_spent.trans ?_)
      · rw [spent_eq]
        gcongr
      · rw [single_eq, ← offset_eq, ← growth_eq]
        gcongr) (own step before) fun place => (pace_mem step place).1
  have scaled := mul_le_mul_of_nonneg_left slope rate_pos.le
  refine le_trans (add_le_add_right ?_ _) (descends step before)
  refine le_trans (le_of_eq ?_) (scaled.trans_eq (by ring))
  rw [stride_eq]
  ring

/-! The witness: `10 ^ 8` heads with `10 ^ 8` bands. -/

example := exists_unitBound_low_loss (heads := 100000000) (bands := 100000000) (size := 1)
  (activationBound := 6) (share := 1) (radius := 1) (spread := 1) (level := 1) (loss := 1)
  (by norm_num) one_pos one_pos one_pos zero_le_one one_pos one_pos (by
    have margin := restMargin_witness
    set number := restMargin oneScale 1 (channelsOf 100000000 100000000)
    rw [Real.exp_neg, mul_inv_lt_iff₀ (Real.exp_pos _)]
    linarith [Real.add_one_le_exp number]) restMargin_witness

end Transformer.CapriMilli.Wide
