module

public import Transformer.TwoBases.TakeoverLaw

/-!
# Weight decay makes the clock take over from the table

Source: `experiments/capri_milli_mixed/README.md`, § *The switch to the clock*, on the model of
`TakeoverLaw.lean`: a clock and a table of the pairs that share the margin `α x² + β y²` of a seen
pair, `0 ≤ β < α`, under gradient flow with weight decay.

* `IsTakeover.score_law`: the law of the two in the size of their scores.
* `IsTakeover.clock_le`: if the pull falls under `decay / (2 α)` at large margins, the clock stays
  bounded.
* `IsTakeover.table_le`: so the table falls at least as fast as `exp (−decay (1 − β / α) t)`.
* `IsTakeover.table_tendsto_zero`: it dies, whatever its start. This is so for units of two factors.
  With three, as in a product unit, a clock that starts below a least share dies, and the table may
  stand (`TableAtRest/RaceEnds.lean`, `RaceWinner.lean`). At a large decay both die (`RaceDies.lean`).
* `IsTakeover.exists_clock_ge`: if the pull is above `decay / (2 α)` at small margins, the clock
  stays above a positive bound.

`TakeoverLogistic.lean` has both for the logistic loss. Without decay the table never falls
(`IsTakeover.table_monotoneOn`).

Capri-Milli agrees with the model only before its switch. With the decay taken away 20,000 updates
before the switch, its table grows and no switch comes; taken away 4,000 updates before it, the
table falls all the same, against `IsTakeover.table_monotoneOn`, and the switch comes. The rate of
`score_law` is the same at all times too, and the measured one is not.

Nor is the network's weight decay the model's `decay`. Measured along the path, its own pull on the
network's table is slightly upward, as an RMSNorm hides the scale of most weights from the scores
(`HiddenScale.lean`). What takes from both parts there is the blur of the steps. `TakeoverPace.lean`
reads `decay` so, and lets the weight decay set the pace (`Pace.lean`): then the table dies without
it too, only later.
-/

@[expose] public section

namespace Transformer.TwoBases

open Set Filter Topology

variable {pull : ℝ → ℝ} {clockGain tableGain decay : ℝ} {clock table : ℝ → ℝ}

/-- **The law of the scores**, `α x²` and `β y²`, what `spectral` measures: the log of the table's
less `β / α` times that of the clock's falls at the constant rate `2 · decay · (1 − β / α)`. -/
theorem IsTakeover.score_law (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) (hgain : 0 < clockGain) (hclock : 0 < clock 0) {t : ℝ} (ht : 0 ≤ t) :
    tableGain * table t ^ 2 = tableGain * table 0 ^ 2 *
      ((clockGain * clock t ^ 2) / (clockGain * clock 0 ^ 2)) ^ (tableGain / clockGain) *
        Real.exp (-(2 * decay * (1 - tableGain / clockGain) * t)) := by
  have hratio : 0 ≤ clock t / clock 0 := div_nonneg (h.clock_pos hpull hclock ht).le hclock.le
  rw [h.table_law hpull hgain hclock ht, mul_pow, mul_pow, Real.rpow_pow_comm hratio,
    ← Real.exp_natCast_mul, mul_div_mul_left _ _ hgain.ne', div_pow]
  push_cast
  ring_nf

/-- **The clock stays bounded** when the pull at margins above `large` is under what holds it up
against the decay. -/
theorem IsTakeover.clock_le (h : IsTakeover pull clockGain tableGain decay clock table)
    (htableGain : 0 ≤ tableGain) {large : ℝ}
    (hlarge : ∀ m, large ≤ m → 2 * clockGain * pull m < decay) {bound : ℝ} (hbound : 0 < bound)
    (hmargin : large ≤ clockGain * bound ^ 2) {start t : ℝ} (hstart : 0 ≤ start)
    (hle : clock start ≤ bound) (ht : start ≤ t) : clock t ≤ bound := by
  refine image_le_of_deriv_right_lt_deriv_boundary (a := start) (b := t) (B := fun _ => bound)
    (B' := fun _ => 0) (fun s hs => (h.1 s (hstart.trans hs.1)).continuousAt.continuousWithinAt)
    (fun s hs => (h.1 s (hstart.trans hs.1)).hasDerivWithinAt) hle
    (fun s => hasDerivAt_const s bound) (fun s _ hs => ?_) ⟨ht, le_rfl⟩
  rw [hs]
  have := hlarge (clockGain * bound ^ 2 + tableGain * table s ^ 2)
    (hmargin.trans (le_add_of_nonneg_right (by positivity)))
  exact mul_neg_of_neg_of_pos (by linarith) hbound

/-- **The table falls exponentially** while the clock is bounded. -/
theorem IsTakeover.table_le (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) (hgain : 0 < clockGain) (htableGain : 0 ≤ tableGain)
    (hclock : 0 < clock 0) (htable : 0 ≤ table 0) {bound t : ℝ} (ht : 0 ≤ t)
    (hbound : clock t ≤ bound) :
    table t ≤ table 0 * (bound / clock 0) ^ (tableGain / clockGain) *
      Real.exp (-(decay * (1 - tableGain / clockGain) * t)) := by
  rw [h.table_law hpull hgain hclock ht]
  have := h.clock_pos hpull hclock ht
  gcongr

/-- The table never goes under 0. -/
lemma IsTakeover.table_nonneg (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) (htable : 0 ≤ table 0) {t : ℝ} (ht : 0 ≤ t) : 0 ≤ table t := by
  obtain ⟨impulse, -, hformula⟩ := h.exists_impulse hpull
  rw [(hformula t ht).2]
  positivity

/-- **With decay the table dies**, whatever its start, if the clock's gain is the larger. -/
theorem IsTakeover.table_tendsto_zero (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) (hdecay : 0 < decay) (htableGain : 0 ≤ tableGain)
    (hgain : tableGain < clockGain) (hclock : 0 < clock 0) (htable : 0 ≤ table 0) {large : ℝ}
    (hlarge : ∀ m, large ≤ m → 2 * clockGain * pull m < decay) :
    Tendsto table atTop (𝓝 0) := by
  have hpos : 0 < clockGain := htableGain.trans_lt hgain
  -- A bound above the clock's start and at a margin above `large`.
  set bound := max (clock 0) (max 1 (large / clockGain)) with hbound
  have hone : 1 ≤ bound := (le_max_left _ _).trans (le_max_right _ _)
  have hmargin : large ≤ clockGain * bound ^ 2 := by
    have h1 : large / clockGain ≤ bound := (le_max_right _ _).trans (le_max_right _ _)
    have h2 : bound ≤ bound ^ 2 := by nlinarith
    rw [← div_le_iff₀' hpos]
    exact h1.trans h2
  have hrate : 0 < decay * (1 - tableGain / clockGain) :=
    mul_pos hdecay (sub_pos.mpr ((div_lt_one hpos).mpr hgain))
  have hlimit : Tendsto (fun t => table 0 * (bound / clock 0) ^ (tableGain / clockGain) *
      Real.exp (-(decay * (1 - tableGain / clockGain) * t))) atTop (𝓝 0) := by
    simpa using (Real.tendsto_exp_neg_atTop_nhds_zero.comp
      (tendsto_id.const_mul_atTop hrate)).const_mul
        (table 0 * (bound / clock 0) ^ (tableGain / clockGain))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlimit ?_ ?_
  · filter_upwards [eventually_ge_atTop 0] with t ht using h.table_nonneg hpull htable ht
  · filter_upwards [eventually_ge_atTop 0] with t ht
    exact h.table_le hpull hpos htableGain hclock htable ht
      (h.clock_le htableGain hlarge (one_pos.trans_le hone) hmargin le_rfl
        (le_max_left _ _) ht)

/-- **The clock does not die with it**: if the pull at margins up to `small` is more than the decay
takes, the clock stays above a positive bound from some time on. -/
theorem IsTakeover.exists_clock_ge (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) (hgain : 0 < clockGain) (hclock : 0 < clock 0)
    (htable : Tendsto table atTop (𝓝 0)) {small : ℝ} (hsmall : 0 < small)
    (hlow : ∀ m, m ≤ small → decay < 2 * clockGain * pull m) :
    ∃ floor > 0, ∃ start, 0 ≤ start ∧ ∀ t, start ≤ t → floor ≤ clock t := by
  -- From `start` on the table's margin is under half of `small`.
  have hmargin : Tendsto (fun t => tableGain * table t ^ 2) atTop (𝓝 0) := by
    simpa using (htable.pow 2).const_mul tableGain
  obtain ⟨start, hstart⟩ := eventually_atTop.mp
    ((hmargin.eventually (gt_mem_nhds (half_pos hsmall))).and (eventually_ge_atTop 0))
  have hstart0 : 0 ≤ start := (hstart start le_rfl).2
  have hclockStart := h.clock_pos hpull hclock hstart0
  set floor := min (clock start) (Real.sqrt (small / 2 / clockGain)) with hfloor
  have hfloorPos : 0 < floor := lt_min hclockStart (Real.sqrt_pos.mpr (by positivity))
  have hfloorMargin : clockGain * floor ^ 2 ≤ small / 2 := by
    have h1 : floor ^ 2 ≤ small / 2 / clockGain := by
      rw [← Real.sq_sqrt (show 0 ≤ small / 2 / clockGain by positivity)]
      exact pow_le_pow_left₀ hfloorPos.le (min_le_right _ _) 2
    rwa [le_div_iff₀' hgain] at h1
  refine ⟨floor, hfloorPos, start, hstart0, fun t ht => ?_⟩
  -- The fence: where the clock is at the floor, it rises.
  have hfence := image_le_of_deriv_right_lt_deriv_boundary (a := start) (b := t)
    (f := fun s => -clock s) (f' := fun s => -((2 * clockGain * pull (clockGain * clock s ^ 2 +
      tableGain * table s ^ 2) - decay) * clock s)) (B := fun _ => -floor) (B' := fun _ => 0)
    (fun s hs => (h.1 s (hstart0.trans hs.1)).continuousAt.continuousWithinAt.neg)
    (fun s hs => (h.1 s (hstart0.trans hs.1)).hasDerivWithinAt.neg)
    (neg_le_neg (min_le_left _ _)) (fun s => hasDerivAt_const s (-floor)) (fun s hs hs' => ?_)
    (right_mem_Icc.mpr ht)
  · exact neg_le_neg_iff.mp hfence
  · have he : clock s = floor := neg_injective hs'
    have hm := hlow (clockGain * clock s ^ 2 + tableGain * table s ^ 2) (by
      rw [he]
      linarith [(hstart s hs.1).1])
    rw [neg_lt_zero, he]
    rw [he] at hm
    exact mul_pos (by linarith) hfloorPos

/-- A pull that is 1 at margins from 1 to 3, more below them and less above. -/
noncomputable def stepPull (m : ℝ) : ℝ := min (max 1 (2 - m)) (4 - m)

lemma continuous_stepPull : Continuous stepPull := by
  unfold stepPull
  fun_prop

/-- With the decay 2 the clock stands at 1 and the table, of half its gain, is `e^{−t}`. -/
lemma isTakeover_stepPull :
    IsTakeover stepPull 1 (1 / 2) 2 (fun _ => 1) (fun t => Real.exp (-t)) := by
  have hone : ∀ t : ℝ, 0 ≤ t → stepPull (1 * 1 ^ 2 + 1 / 2 * Real.exp (-t) ^ 2) = 1 := by
    intro t ht
    have h1 : Real.exp (-t) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    have h2 := Real.exp_pos (-t)
    rw [stepPull, max_eq_left (by nlinarith), min_eq_left (by nlinarith)]
  refine ⟨fun t ht => ?_, fun t ht => ?_⟩
  · rw [hone t ht]
    simpa using hasDerivAt_const t (1 : ℝ)
  · rw [hone t ht]
    exact ((hasDerivAt_neg t).exp).congr_deriv (by ring)

lemma tendsto_stepPull_table : Tendsto (fun t : ℝ => Real.exp (-t)) atTop (𝓝 0) :=
  isTakeover_stepPull.table_tendsto_zero continuous_stepPull two_pos (by norm_num) (by norm_num)
    one_pos (Real.exp_pos _).le (large := 7 / 2) fun m hm => by
      have : stepPull m ≤ 4 - m := min_le_right _ _
      linarith

example : ∃ floor > (0 : ℝ), ∃ start : ℝ, 0 ≤ start ∧ ∀ t, start ≤ t → floor ≤ (1 : ℝ) :=
  isTakeover_stepPull.exists_clock_ge continuous_stepPull one_pos one_pos tendsto_stepPull_table
    (small := 1 / 2) (by norm_num) fun m hm => by
      have : 3 / 2 ≤ stepPull m :=
        le_min ((by linarith : 3 / 2 ≤ 2 - m).trans (le_max_right _ _)) (by linarith)
      linarith

end Transformer.TwoBases
