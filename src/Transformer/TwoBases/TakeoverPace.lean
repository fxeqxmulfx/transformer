module

public import Transformer.TwoBases.Pace
public import Transformer.TwoBases.Takeover

/-!
# The clock takes over from the table without weight decay too, only later

Source: `experiments/capri_milli_mixed/README.md`, §§ *What the loss pushes* and *A model, and where
it fails*. `TakeoverLaw.lean` lets a decay pull on a clock and a table, which the network's decay
does not do. What takes from both there is the blur: each step, whose size the decay sets, undoes a
part of each, and the loss rebuilds it. So read the constant `decay` of `IsTakeover` as a `blur` for
each unit of the squares of the steps against the weights, and its time as the sum of those squares;
the weight decay then sets the pace alone.

* `isTakeover_iff`: `IsTakeover` is the run of pace 1 along `takeoverField`.
* `IsPaced.table_law_without_decay`: without weight decay the table falls by a power of the time,
  `(1 + kick t / start) ^ (−blur (1 − β / α))`, besides what it gains from the clock.
* `IsPaced.table_tendsto_zero_without_decay`: so it dies all the same.
* `IsPaced.table_law_with_decay`: with the weights at rest it falls exponentially.

This replaces "without decay the table never falls" (`IsTakeover.table_monotoneOn`), which the
network broke. Two faults of the model stay. The blur is one for both parts, and in the network a
step takes four to six times as much of the clock as of the table; and the clock gains on the table
at one rate, where the network's is some 40 times faster in the switch than before it.
-/

@[expose] public section

namespace Transformer.TwoBases

open Set Filter Topology

variable {pull : ℝ → ℝ} {clockGain tableGain blur : ℝ}

/-- The field of `IsTakeover` on the pairs of a clock and a table. -/
def takeoverField (pull : ℝ → ℝ) (clockGain tableGain blur : ℝ) (state : ℝ × ℝ) : ℝ × ℝ :=
  ((2 * clockGain * pull (clockGain * state.1 ^ 2 + tableGain * state.2 ^ 2) - blur) * state.1,
    (2 * tableGain * pull (clockGain * state.1 ^ 2 + tableGain * state.2 ^ 2) - blur) * state.2)

/-- The flow of the clock and the table is the run of pace 1 along its field. -/
theorem isTakeover_iff {state : ℝ → ℝ × ℝ} :
    IsTakeover pull clockGain tableGain blur (fun t => (state t).1) (fun t => (state t).2) ↔
      IsPaced (takeoverField pull clockGain tableGain blur) (fun _ => 1) state := by
  constructor
  · intro h t ht
    simpa [takeoverField] using (h.1 t ht).prodMk (h.2 t ht)
  · intro h
    have hpair : ∀ t, 0 ≤ t →
        HasDerivAt state (takeoverField pull clockGain tableGain blur (state t)) t := fun t ht => by
      simpa using h t ht
    exact ⟨fun t ht => (hpair t ht).fst, fun t ht => (hpair t ht).snd⟩

section Laws

variable {state : ℝ → ℝ × ℝ} {start kick : ℝ}

/-- **With the weights at rest** at the size `start` the table falls exponentially, besides what it
gains from the clock. -/
theorem IsPaced.table_law_with_decay
    (h : IsPaced (takeoverField pull clockGain tableGain blur) (fun _ => kick / start) state)
    (hpull : Continuous pull) (hgain : 0 < clockGain) (hclock : 0 < (state 0).1)
    (hstart : 0 < start) (hkick : 0 < kick) {t : ℝ} (ht : 0 ≤ t) :
    (state t).2 = (state 0).2 * ((state t).1 / (state 0).1) ^ (tableGain / clockGain) *
      Real.exp (-(blur * (1 - tableGain / clockGain) * (kick / start * t))) := by
  have hpace := div_pos hkick hstart
  have hlaw := (isTakeover_iff.mpr (h.of_const hpace)).table_law hpull hgain (by simpa using hclock)
    (t := kick / start * t) (by positivity)
  simpa [mul_div_cancel_left₀ _ hpace.ne'] using hlaw

/-- The run without weight decay at `t` is the flow at the log of the weights' growth. -/
private lemma back_log (hstart : 0 < start) (hkick : 0 < kick) {t : ℝ} (ht : 0 ≤ t) :
    (Real.exp (Real.log (1 + kick / start * t)) - 1) / (kick / start) = t := by
  have hpace := div_pos hkick hstart
  rw [Real.exp_log (by positivity), add_sub_cancel_left, mul_div_cancel_left₀ _ hpace.ne']

/-- **Without weight decay** the same fall is a power of the time. -/
theorem IsPaced.table_law_without_decay
    (h : IsPaced (takeoverField pull clockGain tableGain blur)
      (fun t => kick / (start + kick * t)) state)
    (hpull : Continuous pull) (hgain : 0 < clockGain) (hclock : 0 < (state 0).1)
    (hstart : 0 < start) (hkick : 0 < kick) {t : ℝ} (ht : 0 ≤ t) :
    (state t).2 = (state 0).2 * ((state t).1 / (state 0).1) ^ (tableGain / clockGain) *
      (1 + kick / start * t) ^ (-(blur * (1 - tableGain / clockGain))) := by
  have hpace := div_pos hkick hstart
  have hgrowth : 0 < 1 + kick / start * t := by positivity
  have hlaw := (isTakeover_iff.mpr (h.of_line hstart hkick)).table_law hpull hgain
    (by simpa using hclock) (Real.log_nonneg (le_add_of_nonneg_right (by positivity)))
    (t := Real.log (1 + kick / start * t))
  simp only [back_log hstart hkick ht, Real.exp_zero, sub_self, zero_div] at hlaw
  rw [hlaw, Real.rpow_def_of_pos hgrowth]
  ring_nf

/-- **The table dies without weight decay too**, if the clock's gain is the larger and the pull at
large margins is under what the blur takes. -/
theorem IsPaced.table_tendsto_zero_without_decay
    (h : IsPaced (takeoverField pull clockGain tableGain blur)
      (fun t => kick / (start + kick * t)) state)
    (hpull : Continuous pull) (hblur : 0 < blur) (htableGain : 0 ≤ tableGain)
    (hgain : tableGain < clockGain) (hclock : 0 < (state 0).1) (htable : 0 ≤ (state 0).2)
    (hstart : 0 < start) (hkick : 0 < kick) {large : ℝ}
    (hlarge : ∀ m, large ≤ m → 2 * clockGain * pull m < blur) :
    Tendsto (fun t => (state t).2) atTop (𝓝 0) := by
  have hdies := (isTakeover_iff.mpr (h.of_line hstart hkick)).table_tendsto_zero hpull hblur
    htableGain hgain (by simpa using hclock) (by simpa using htable) hlarge
  have hclockTime : Tendsto (fun t => Real.log (1 + kick / start * t)) atTop atTop :=
    Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_left _ 1
      (tendsto_id.const_mul_atTop (div_pos hkick hstart)))
  refine (hdies.comp hclockTime).congr' ?_
  filter_upwards [eventually_ge_atTop 0] with t ht
  simp only [Function.comp_apply, back_log hstart hkick ht]

end Laws

/-- Under the pull `stepPull` and the blur 2 a clock at 1 stands; without weight decay a table of
half its gain falls as `1 / (1 + t)`. -/
lemma isPaced_stepPull : IsPaced (takeoverField stepPull 1 (1 / 2) 2) (fun t => 1 / (1 + 1 * t))
    fun t => (1, (1 + t)⁻¹) := by
  intro t ht
  have hone : stepPull (1 * 1 ^ 2 + 1 / 2 * (1 + t)⁻¹ ^ 2) = 1 := by
    have h1 : (1 + t)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by linarith)
    have h2 : 0 < (1 + t)⁻¹ := by positivity
    rw [stepPull, max_eq_left (by nlinarith), min_eq_left (by nlinarith)]
  have hne : 1 + t ≠ 0 := by positivity
  refine ((hasDerivAt_const t (1 : ℝ)).prodMk
    (((hasDerivAt_id t).const_add 1).inv hne)).congr_deriv ?_
  ext
  · simp only [takeoverField, hone, Prod.smul_mk, smul_eq_mul]
    ring
  · simp only [takeoverField, hone, Prod.smul_mk, smul_eq_mul, id]
    field_simp
    ring

example : Tendsto (fun t : ℝ => (1 + t)⁻¹) atTop (𝓝 0) :=
  isPaced_stepPull.table_tendsto_zero_without_decay continuous_stepPull two_pos (by norm_num)
    (by norm_num) one_pos (by norm_num) one_pos one_pos (large := 7 / 2) fun m hm => by
      have : stepPull m ≤ 4 - m := min_le_right _ _
      linarith

example := isPaced_stepPull.table_law_without_decay continuous_stepPull one_pos one_pos one_pos
  one_pos (t := 3) (by norm_num)

/-- With the weights at rest at the size 1 and steps of size 1 the same table falls as `e^(−t)`. -/
example := IsPaced.table_law_with_decay (kick := 1) (start := 1) (t := 3)
  (state := fun t => ((1 : ℝ), Real.exp (-t)))
  (by simpa using
    (isTakeover_iff (state := fun t => ((1 : ℝ), Real.exp (-t)))).mp isTakeover_stepPull)
  continuous_stepPull one_pos one_pos one_pos one_pos (by norm_num)

end Transformer.TwoBases
