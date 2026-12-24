module

public import Transformer.CapriMilli.Wide.JointRateSquares
public import Transformer.CapriMilli.Wide.JointRateStart

/-!
# A much wider Capri-Milli, all weights trained together: the loss falls in a bounded time

`exists_time_low_loss`: gradient descent on all weights of Capri-Milli v3 with one block and one
pass, on the full table. The matrix `Down` moves at the rate, every other weight at any pace between
`0` and `1` times the rate. The rate may change from step to step. From every good start
(`RateStart`) the loss of all weights is below `2 loss` once the time has reached a fixed number, if
there are enough units and the decay and the rates are small. Neither how many units are enough nor
this number depends on the decay, the rates, the paces or the start.

Time is counted in the sum of the rates of the steps, times the number `m` of units.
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

/-- **The loss falls below `2 loss` in a bounded time from every good start**, with enough units,
for all small rates and all schedules in which `Down` moves at the full rate. At the start it is at
most `level`. -/
theorem exists_time_low_loss {heads bands : ℕ+}
    {activationBound size share radius spread level loss : ℝ}
    (bound_pos : 0 < activationBound) (size_pos : 0 < size) (share_pos : 0 < share)
    (radius_pos : 0 < radius) (spread_nonneg : 0 ≤ spread) (level_pos : 0 < level)
    (loss_pos : 0 < loss)
    (above : 96 * Real.exp (-restMargin oneScale size (channelsOf heads bands)) < loss)
    (below : 903264 * level < restMargin oneScale size (channelsOf heads bands)) :
    ∃ unitBound : ℕ, ∃ time > (0 : ℝ), ∀ units : ℕ+, unitBound ≤ units → ∀ total : ℝ, 0 ≤ total →
      ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      (∀ start : EuclideanSpace ℝ (Coordinate (divisionShape (widened heads bands units))),
        decayedSquares (WithLp.ofLp start) ≤ total →
        meanLoss (shape := widened heads bands units) activationBound Finset.univ start + 1 ≤
          level →
        jointLoss (shape := widened heads bands units) activationBound decay start ≤ level) ∧
      ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ step, 0 < rates step ∧ rates step < rateBound) →
      ∀ last : ℕ, time ≤ (units : ℕ) * elapsed rates last →
      (units : ℕ) * elapsed rates last ≤ time + 1 →
      ∀ start : EuclideanSpace ℝ (Coordinate (divisionShape (widened heads bands units))),
      RateStart activationBound size share radius spread (WithLp.ofLp start) →
      decayedSquares (WithLp.ofLp start) ≤ total →
      meanLoss (shape := widened heads bands units) activationBound Finset.univ start + 1 ≤ level →
      ∀ pace : ℕ → Coordinate (divisionShape (widened heads bands units)) → ℝ,
      (∀ step < last, ∀ entry, pace step (lastEntry _ entry) = 1) →
      (∀ step coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1) →
      jointLoss (shape := widened heads bands units) activationBound decay (ratedRun (jointLoss
        (shape := widened heads bands units) activationBound decay) rates pace start last) <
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
  refine ⟨unitBound, time, time_pos, fun units wide total total_nonneg => ?_⟩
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
  have split (point : EuclideanSpace ℝ (Coordinate (divisionShape (widened heads bands units)))) :
      jointLoss (shape := widened heads bands units) activationBound decay point =
        meanLoss (shape := widened heads bands units) activationBound Finset.univ point +
          decay / 2 * decayedSquares (WithLp.ofLp point) := rfl
  have begins (start : EuclideanSpace ℝ (Coordinate (divisionShape (widened heads bands units))))
      (bounded : decayedSquares (WithLp.ofLp start) ≤ total)
      (low : meanLoss (shape := widened heads bands units) activationBound Finset.univ start + 1 ≤
        level) :
      jointLoss (shape := widened heads bands units) activationBound decay start ≤ level := by
    rw [split]
    have := mul_le_mul_of_nonneg_left bounded decay_pos.le
    linarith [decay_total.trans (min_le_right _ _)]
  refine ⟨begins, rateBound, rateBound_pos, fun rates rates_mem last last_ge last_le start good
    bounded low pace own pace_mem => ?_⟩
  have start_le := begins start bounded low
  have rates_nonneg (step : ℕ) : 0 ≤ rates step := (rates_mem step).1.le
  have brief : 2 * elapsed rates last * level ≤ room := by
    refine le_of_mul_le_mul_right (le_trans ?_ wide_real) count_pos
    have := mul_le_mul_of_nonneg_right last_le level_pos.le
    linarith
  have earlier {step : ℕ} (before : step ≤ last) :
      2 * elapsed rates step * level ≤ 2 * elapsed rates last * level := by
    have := elapsed_mono rates_nonneg before
    gcongr
  obtain ⟨near, descends⟩ := near_of_lowers (decayed := decays) (rates := rates)
    (bound := fun _ => 2) (jointLoss_nonneg activationBound decay_pos.le) rates_nonneg
    (fun step _ => lowers _ (rates_nonneg step) (rates_mem step).2) pace_mem start_le good.undecayed
    (last := last) fun step before => by
      have := Real.sqrt_le_one.2 (((earlier before.le).trans brief).trans (min_le_left _ _))
      linarith
  set run := ratedRun (jointLoss (shape := widened heads bands units) activationBound decay) rates
    pace start with run_eq
  by_contra stays
  have later (step : ℕ) (before : step ≤ last) :
      2 * loss ≤
        jointLoss (shape := widened heads bands units) activationBound decay (run step) := by
    exact (not_lt.1 stays).trans (energy_le_of_descends (energy := fun step =>
      jointLoss (shape := widened heads bands units) activationBound decay (run step))
      (fun other inside => (le_add_of_nonneg_right (mul_nonneg
        (div_nonneg (rates_nonneg other) zero_le_two)
        (pacedSquares_nonneg (fun place => (pace_mem other place).1) _))).trans
          (descends other inside))
      before le_rfl)
  have strides (step : ℕ) :
      elapsed (fun past => (units : ℕ) * rates past) step = (units : ℕ) * elapsed rates step :=
    (Finset.mul_sum _ _ _).symm
  refine (jointLoss_nonneg activationBound decay_pos.le (run last)).not_gt
    (falls (fun step => (units : ℕ) * rates step) (fun step => mul_pos count_pos (rates_mem step).1)
      (fun step => jointLoss (shape := widened heads bands units) activationBound decay (run step))
      start_le last (by rwa [strides]) fun step before => ?_)
  rw [strides]
  obtain ⟨lower, close⟩ := near step before.le
  have time_nonneg := elapsed_nonneg rates_nonneg step
  have spent_time : (units : ℕ) * elapsed rates step ≤ long :=
    (mul_le_mul_of_nonneg_left (elapsed_mono rates_nonneg before.le) count_pos.le).trans last_le
  have close_room : ‖run step - start‖ ^ 2 ≤ room :=
    close.trans ((earlier before.le).trans brief)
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
  have width_pos : 0 < √(offset + growth * ((units : ℕ) * elapsed rates step)) :=
    Real.sqrt_pos.2 (by positivity)
  have slope := slope_of_near bound_pos size_pos share_pos level_pos.le spread_nonneg loss_pos
    (time := (units : ℕ) * elapsed rates step) (by positivity) decay_pos.le above below good
    (point := run step) (abs_le_of_sq_le_sq' (close_room.trans (min_le_right _ _)) radius_pos.le).2
    (by
      have := mul_le_mul_of_nonneg_left close count_pos.le
      linarith)
    (by linarith [later step before.le]) (by linarith) (by
      refine le_trans ?_ (decay_spent.trans ?_)
      · rw [spent_eq]
        gcongr
      · rw [single_eq, ← offset_eq, ← growth_eq]
        gcongr) (own step before) fun place => (pace_mem step place).1
  have scaled := mul_le_mul_of_nonneg_left slope (rates_nonneg step)
  refine le_trans (add_le_add_right ?_ _) (descends step before)
  refine le_trans (le_of_eq ?_) (scaled.trans_eq (by ring))
  ring

/-! `JointRateRun.lean` applies the theorem to `10 ^ 8` heads with `10 ^ 8` bands. -/

end Transformer.CapriMilli.Wide
