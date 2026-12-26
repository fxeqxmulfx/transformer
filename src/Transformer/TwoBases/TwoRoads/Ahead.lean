module

public import Transformer.TwoBases.TwoRoads.Fate

/-!
# Without a weight decay: which of two sizes is first

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the race of the two roads; a tool of
`First`.

Two sizes move by `size' = gain · size ^ 2 - size ^ 5`, each with its own gain. `first_at_one`: if
`gain' · start'` is at most `3 / 4` of `(gain - 1) · start`, then by the time at which the first is
`1` the other has grown by at most a factor `4`. The reason is that `1 / size` falls at most by
`gain` in a unit of time, and near the start by almost as much.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Topology
open Transformer.TwoBases.Standstill (inv_pow_ge inv_pow_le)

/-- Without a weight decay every size below the rest size is pulled up. -/
lemma IsRestSize.pulled {gain top size : ℝ} (rests : IsRestSize gain 0 top) (size_pos : 0 < size)
    (below : size < top) : 0 < gain * size - size ^ 4 := by
  have full := (mul_eq_zero.1 rests.2.1).resolve_left rests.1.ne'
  have cube := pow_lt_pow_left₀ below size_pos.le three_ne_zero
  have := mul_pos size_pos (sub_pos.2 cube)
  nlinarith

/-- The faster of two sizes has come to `1`: how far the other one is. -/
lemma inv_later_ge {gain gain' start start' top duration : ℝ} {size size' : ℝ → ℝ}
    (gain_large : 1 < gain) (start_pos : 0 < start) (start_pos' : 0 < start')
    (rests : IsRestSize gain 0 top) (duration_nonneg : 0 ≤ duration)
    (moves : ∀ time, 0 ≤ time → HasDerivAt size (speed gain 0 (size time)) time)
    (moves' : ∀ time, 0 ≤ time → HasDerivAt size' (speed gain' 0 (size' time)) time)
    (inside : ∀ time, 0 ≤ time → start ≤ size time ∧ size time ≤ top)
    (inside' : ∀ time, 0 ≤ time → start' ≤ size' time) (gain_nonneg' : 0 ≤ gain')
    (begins : size 0 = start) (begins' : size' 0 = start') (ends : size duration = 1) :
    start'⁻¹ - gain' / (gain - 1) * (start⁻¹ - 1) ≤ (size' duration)⁻¹ := by
  have rises : MonotoneOn size (Set.Ici 0) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici 0)
      (fun time member => (moves time member).continuousAt.continuousWithinAt)
      (fun time member => (moves time (interior_subset member)).hasDerivWithinAt)
      fun time member => ?_
    have between := inside time (interior_subset member)
    have positive := start_pos.trans_le between.1
    have cube := pow_le_pow_left₀ positive.le between.2 3
    have full : top ^ 3 = gain := by
      have := rests.2.1
      have := (mul_eq_zero.1 this).resolve_left rests.1.ne'
      linarith
    rw [speed]
    nlinarith [mul_nonneg (sq_nonneg (size time)) (sub_nonneg.2 (cube.trans full.le))]
  have fast := inv_pow_le (power := 1) (gain := gain - 1) duration_nonneg
    (fun time member => start_pos.trans_le (inside time member.1).1)
    (fun time member => moves time member.1) fun time member => by
      have positive := start_pos.trans_le (inside time member.1).1
      have small : size time ≤ 1 := ends ▸ rises member.1 (Set.mem_Ici.2 duration_nonneg) member.2
      have cube := pow_le_one₀ positive.le small (n := 3)
      rw [speed, one_add_one_eq_two]
      nlinarith [mul_nonneg (sq_nonneg (size time)) (sub_nonneg.2 cube)]
  have slow := inv_pow_ge (power := 1) (gain := gain') duration_nonneg
    (fun time member => start_pos'.trans_le (inside' time member.1))
    (fun time member => moves' time member.1) fun time member => by
      have positive := start_pos'.trans_le (inside' time member.1)
      rw [speed, one_add_one_eq_two]
      linarith [pow_pos positive 5]
  simp only [begins, begins', ends, pow_one, inv_one, Nat.cast_one, one_mul] at fast slow
  have room : 0 < gain - 1 := sub_pos.2 gain_large
  have waited : gain' * duration ≤ gain' / (gain - 1) * (start⁻¹ - 1) := by
    rw [div_mul_eq_mul_div, le_div_iff₀ room, mul_assoc]
    exact mul_le_mul_of_nonneg_left (by linarith) gain_nonneg'
  linarith

/-- A line passes the size `1` on its way to a rest size above `1`. -/
lemma exists_size_one {size : ℝ → ℝ} {top : ℝ} (steady : ContinuousOn size (Set.Ici 0))
    (begins : size 0 < 1) (ends : Tendsto size atTop (𝓝 top)) (large : 1 < top) :
    ∃ duration, 0 ≤ duration ∧ size duration = 1 := by
  obtain ⟨late, past, nonneg⟩ := ((ends.eventually (lt_mem_nhds large)).and
    (eventually_ge_atTop 0)).exists
  obtain ⟨duration, member, value⟩ := intermediate_value_Icc nonneg
    (steady.mono Set.Icc_subset_Ici_self)
    (⟨begins.le, past.le⟩ : (1 : ℝ) ∈ Set.Icc (size 0) (size late))
  exact ⟨duration, member.1, value⟩

/-- Without a weight decay the rest size is above `1` when the gain is. -/
lemma IsRestSize.one_lt {gain top : ℝ} (rests : IsRestSize gain 0 top) (gain_large : 1 < gain) :
    1 < top := by
  have full := (mul_eq_zero.1 rests.2.1).resolve_left rests.1.ne'
  by_contra small
  have := pow_le_one₀ rests.1.le (not_lt.1 small) (n := 3)
  linarith

/-- Two sizes without a weight decay, of which the first has the larger pull at the start: at some
time it is `1`, and by then the other has grown by at most a factor `4`. -/
lemma first_at_one {gain gain' start start' top : ℝ} {size size' : ℝ → ℝ} (gain_large : 1 < gain)
    (gain_large' : 1 < gain') (start_pos : 0 < start) (start_pos' : 0 < start') (small : start < 1)
    (small' : start' < 1) (rests : IsRestSize gain 0 top)
    (ahead : gain' * start' ≤ 3 / 4 * ((gain - 1) * start))
    (moves : ∀ time, 0 ≤ time → HasDerivAt size (speed gain 0 (size time)) time)
    (moves' : ∀ time, 0 ≤ time → HasDerivAt size' (speed gain' 0 (size' time)) time)
    (inside : ∀ time, 0 ≤ time → size time ≤ top) (begins : size 0 = start)
    (begins' : size' 0 = start') : ∃ duration, 0 ≤ duration ∧ size duration = 1 ∧
      start' ≤ size' duration ∧ size' duration ≤ 4 * start' := by
  have pull : 0 < speed gain 0 start := by
    rw [speed_eq, sub_zero]
    exact mul_pos start_pos (rests.pulled start_pos (small.trans (rests.one_lt gain_large)))
  have pull' : 0 < speed gain' 0 start' := by
    rw [speed_eq]
    have := pow_le_one₀ start_pos'.le small'.le (n := 3)
    exact mul_pos start_pos' (by nlinarith [mul_pos start_pos' (sub_pos.2 gain_large')])
  have ends := tendsto_path_grows rests start_pos
    (rests.pulled start_pos (small.trans (rests.one_lt gain_large))) moves inside begins
  obtain ⟨duration, nonneg, value⟩ := exists_size_one
    (fun time member => (moves time member).continuousAt.continuousWithinAt)
    (begins.trans_lt small) ends (rests.one_lt gain_large)
  have low' := start_le_path moves' begins' pull' nonneg
  refine ⟨duration, nonneg, value, low', ?_⟩
  have bound := inv_later_ge gain_large start_pos start_pos' rests nonneg moves moves'
    (fun time later => ⟨start_le_path moves begins pull later, inside time later⟩)
    (fun time later => start_le_path moves' begins' pull' later) (by linarith) begins begins' value
  have room : 0 < gain - 1 := sub_pos.2 gain_large
  have share : gain' / (gain - 1) * (start⁻¹ - 1) ≤ 3 / 4 * start'⁻¹ := by
    calc gain' / (gain - 1) * (start⁻¹ - 1) ≤ gain' / (gain - 1) * start⁻¹ :=
          mul_le_mul_of_nonneg_left (by linarith) (div_nonneg (by linarith) room.le)
      _ ≤ 3 / 4 * start'⁻¹ := by
          rw [← div_eq_mul_inv, ← div_eq_mul_inv, div_div,
            div_le_div_iff₀ (by positivity) start_pos']
          exact ahead
  have quarter : (4 * start')⁻¹ ≤ (size' duration)⁻¹ := by
    rw [mul_inv]
    linarith
  exact (inv_le_inv₀ (by positivity) (start_pos'.trans_le low')).1 quarter

example : ∃ (size size' : ℝ → ℝ) (duration : ℝ), 0 ≤ duration ∧ size' 0 = 1 / 10 ∧
    size duration = 1 ∧ size' duration ≤ 2 / 5 := by
  have cube : (2 : ℝ) * (8 - 2 ^ 3) = 0 := by norm_num
  have rests : IsRestSize 8 0 2 := ⟨by norm_num, cube, by norm_num⟩
  have rests' : IsRestSize (27 / 8) 0 (3 / 2) := ⟨by norm_num, by norm_num, by norm_num⟩
  obtain ⟨size, begins, moves⟩ := exists_path rests (start := 1 / 10) (by norm_num) (by norm_num)
  obtain ⟨size', begins', moves'⟩ := exists_path rests' (start := 1 / 10) (by norm_num)
    (by norm_num)
  obtain ⟨duration, nonneg, value, -, high⟩ := first_at_one (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) rests (by norm_num)
    (fun time _ => (moves time).1) (fun time _ => (moves' time).1) (fun time _ => (moves time).2.2)
    begins begins'
  exact ⟨size, size', duration, nonneg, begins', value, by linarith⟩

end Transformer.TwoBases.TwoRoads
