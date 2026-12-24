module

public import Transformer.CapriMilli.Wide.JointRateFall

/-!
# A much wider Capri-Milli at one learning rate: the loss falls

`exists_unitBound_low_loss`: gradient descent on all weights of Capri-Milli v3 with one block and
one pass, on the full table. The matrix `Down` moves at the rate, every other weight at any pace
between `0` and `1` times the rate, and the rate is the same at all steps. From every good start
(`RateStart`) the loss of all weights is below `2 loss` after the same number of steps for all these
starts and paces, if there are enough units and the decay and the rate are small. How many units are
enough does not depend on them.

It is the case of one rate of `exists_time_low_loss`, whose file has the proof. That theorem asks
for a number of steps at which the time has just passed a given number: `exists_elapsed_between`.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; plain gradient descent on the full table is chosen here.
-/

@[expose] public section

open Filter
open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Wide

/-- If the time grows without a bound and each step adds at most `1` to `count` times the time, some
step is the first at which it has reached a given number, and there it exceeds it by at most `1`. -/
theorem exists_elapsed_between {rates : ℕ → ℝ} {count time : ℝ} (count_pos : 0 < count)
    (time_pos : 0 < time) (short : ∀ step, count * rates step ≤ 1)
    (endless : Tendsto (elapsed rates) atTop atTop) :
    ∃ last : ℕ, time ≤ count * elapsed rates last ∧ count * elapsed rates last ≤ time + 1 := by
  classical
  have reached : ∃ last : ℕ, time ≤ count * elapsed rates last :=
    ((endless.const_mul_atTop count_pos).eventually_ge_atTop time).exists
  refine ⟨Nat.find reached, Nat.find_spec reached, ?_⟩
  rcases first_eq : Nat.find reached with _ | before
  · have := Nat.find_spec reached
    rw [first_eq, elapsed_zero, mul_zero] at this
    linarith
  · have early := Nat.find_min reached (m := before) (by omega)
    rw [elapsed_succ, mul_add]
    linarith [short before]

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
  obtain ⟨unitBound, time, time_pos, falls⟩ := exists_time_low_loss bound_pos size_pos share_pos
    radius_pos spread_nonneg level_pos loss_pos above below
  refine ⟨unitBound, fun units wide total total_nonneg => ?_⟩
  have count_pos : (0 : ℝ) < (units : ℕ) := by exact_mod_cast units.pos
  obtain ⟨decayBound, decayBound_pos, rates⟩ := falls units wide total total_nonneg
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨-, rateBound, rateBound_pos, runs⟩ := rates decay decay_pos decay_lt
  refine ⟨min rateBound (1 / (units : ℕ)), lt_min rateBound_pos (by positivity),
    fun rate rate_pos rate_lt => ?_⟩
  have short : (units : ℕ) * rate ≤ 1 := by
    have := (rate_lt.trans_le (min_le_right _ _)).le
    rwa [le_div_iff₀ count_pos, mul_comm] at this
  obtain ⟨last, last_ge, last_le⟩ := exists_elapsed_between (rates := fun _ => rate) count_pos
    time_pos (fun _ => short) (by
      simp only [funext (elapsed_const rate)]
      exact tendsto_natCast_atTop_atTop.atTop_mul_const rate_pos)
  refine ⟨last, fun start good bounded low pace own pace_mem => ?_⟩
  rw [← ratedRun_const]
  exact runs (fun _ => rate) (fun _ => ⟨rate_pos, rate_lt.trans_le (min_le_left _ _)⟩) last last_ge
    last_le start good bounded low pace own pace_mem

/-! The witnesses: steps of the size `1`, and `10 ^ 8` heads with `10 ^ 8` bands. -/

example := exists_elapsed_between (rates := fun _ => 1) (count := 1) (time := 5) one_pos
  (by norm_num) (fun _ => by norm_num) (by
    simp only [funext (elapsed_const 1), mul_one]
    exact tendsto_natCast_atTop_atTop)

private theorem witness_small : 96 * Real.exp (-restMargin oneScale 1
    (channelsOf 100000000 100000000)) < 1 := by
  have margin := restMargin_witness
  set number := restMargin oneScale 1 (channelsOf 100000000 100000000)
  rw [Real.exp_neg, mul_inv_lt_iff₀ (Real.exp_pos _)]
  linarith [Real.add_one_le_exp number]

example := exists_time_low_loss (heads := 100000000) (bands := 100000000) (size := 1)
  (activationBound := 6) (share := 1) (radius := 1) (spread := 1) (level := 1) (loss := 1)
  (by norm_num) one_pos one_pos one_pos zero_le_one one_pos one_pos witness_small restMargin_witness

example := exists_unitBound_low_loss (heads := 100000000) (bands := 100000000) (size := 1)
  (activationBound := 6) (share := 1) (radius := 1) (spread := 1) (level := 1) (loss := 1)
  (by norm_num) one_pos one_pos one_pos zero_le_one one_pos one_pos witness_small restMargin_witness

end Transformer.CapriMilli.Wide
