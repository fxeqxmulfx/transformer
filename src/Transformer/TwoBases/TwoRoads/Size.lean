module

public import Mathlib.Analysis.Convex.Deriv
public import Transformer.Landscape.GlobalFlow.Interval
public import Transformer.TwoBases.TwoRoads.Lines

/-!
# One size with a weight decay: where it rests, and that it moves for all time

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the race of the two roads. A line of
a road moves by `size' = gain · size ^ 2 - size ^ 5 - decay · size` (`Lines`).

* `IsRestSize`: the size at which a grown line rests, the larger root of
  `size · (gain - size ^ 3) = decay`. `exists_isRestSize` has one for every small decay.
* `exists_path`: from a start below that size the equation has a solution for all time.
* `path_le_start`, `start_le_path`: a start that falls at first falls for good, and one that rises
  never comes back to itself.

`Fate` has where the size ends.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Set Filter Topology

/-- **The size at which a grown line rests**: there the pull equals the decay, and it is past the
hump of the pull, so a little more size is pulled back and a little less is pulled up. -/
def IsRestSize (gain decay size : ℝ) : Prop :=
  0 < size ∧ size * (gain - size ^ 3) = decay ∧ gain < 4 * size ^ 3

variable {gain decay start top : ℝ}

lemma speed_eq (gain decay size : ℝ) :
    speed gain decay size = size * (gain * size - size ^ 4 - decay) := by
  rw [speed]
  ring

lemma IsRestSize.speed_eq_zero (rests : IsRestSize gain decay top) : speed gain decay top = 0 := by
  rw [speed_eq, ← rests.2.1]
  ring

/-- For a small decay there is such a size. -/
lemma exists_isRestSize {point : ℝ} (point_pos : 0 < point) (hump : gain ≤ 4 * point ^ 3)
    (decay_nonneg : 0 ≤ decay) (small : decay < point * (gain - point ^ 3)) :
    ∃ size, IsRestSize gain decay size := by
  have room : point ^ 3 < gain := by
    by_contra above
    have : point * (gain - point ^ 3) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos point_pos.le (by linarith [not_lt.1 above])
    linarith
  have gain_pos : 0 < gain := (pow_pos point_pos 3).trans room
  set last := gain ^ ((3 : ℝ)⁻¹) with last_eq
  have cube : last ^ 3 = gain := by
    rw [last_eq, ← Real.rpow_natCast, ← Real.rpow_mul gain_pos.le]
    norm_num
  have order : point ≤ last := by
    by_contra above
    have := pow_lt_pow_left₀ (not_le.1 above) (Real.rpow_nonneg gain_pos.le _) three_ne_zero
    linarith
  obtain ⟨size, member, value⟩ := intermediate_value_Icc'
    (f := fun size => size * (gain - size ^ 3)) order (by fun_prop)
    (⟨by rw [cube]; simpa using decay_nonneg, small.le⟩ : decay ∈
      Icc (last * (gain - last ^ 3)) (point * (gain - point ^ 3)))
  have further : point < size := member.1.lt_of_ne fun same => by
    subst same
    exact small.ne' value
  refine ⟨size, point_pos.trans further, value, ?_⟩
  have := pow_lt_pow_left₀ further point_pos.le three_ne_zero
  linarith

/-- A start above the rim is below the rest size. -/
lemma IsRestSize.lt_of_grows (rests : IsRestSize gain decay top)
    (above : decay < gain * start - start ^ 4) : start < top := by
  by_contra beyond
  obtain ⟨top_pos, value, hump⟩ := rests
  have further : top ≤ start := not_lt.1 beyond
  have sum : gain < start ^ 3 + start ^ 2 * top + start * top ^ 2 + top ^ 3 := by
    have one := pow_le_pow_left₀ top_pos.le further 3
    have two := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ top_pos.le further 2) top_pos.le
    have three := mul_le_mul_of_nonneg_right further (sq_nonneg top)
    linarith
  have := mul_nonneg (sub_nonneg.2 further) (sub_pos.2 sum).le
  nlinarith

/-- **From a start below the rest size the line moves for all time**, and stays between `0` and that
size. -/
lemma exists_path (rests : IsRestSize gain decay top) (start_nonneg : 0 ≤ start)
    (below : start ≤ top) : ∃ path : ℝ → ℝ, path 0 = start ∧
      ∀ time, HasDerivAt path (speed gain decay (path time)) time ∧ path time ∈ Icc 0 top :=
  Landscape.GlobalFlow.exists_global_Icc (F := speed gain decay)
    (ContDiff.locallyLipschitz (𝕂 := ℝ) (by unfold speed; fun_prop)) (by simp [speed])
      rests.speed_eq_zero ⟨start_nonneg, below⟩

variable {path : ℝ → ℝ}

/-- A start below the rim falls for good. -/
lemma path_le_start (moves : ∀ time, 0 ≤ time → HasDerivAt path (speed gain decay (path time)) time)
    (begins : path 0 = start) (falls : speed gain decay start < 0) {time : ℝ}
    (time_nonneg : 0 ≤ time) : path time ≤ start :=
  image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := time) (B := fun _ => start)
    (B' := fun _ => 0) (f' := fun moment => speed gain decay (path moment))
    (fun moment member => (moves moment member.1).continuousAt.continuousWithinAt)
    (fun moment member => (moves moment member.1).hasDerivWithinAt) begins.le
    (fun moment => hasDerivAt_const moment start) (fun moment _ same => by rwa [same])
    ⟨time_nonneg, le_rfl⟩

/-- A start above the rim never falls below itself. -/
lemma start_le_path (moves : ∀ time, 0 ≤ time → HasDerivAt path (speed gain decay (path time)) time)
    (begins : path 0 = start) (rises : 0 < speed gain decay start) {time : ℝ}
    (time_nonneg : 0 ≤ time) : start ≤ path time := by
  refine neg_le_neg_iff.1 (image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := time)
    (f := fun moment => -path moment) (B := fun _ => -start)
    (B' := fun _ => 0) (f' := fun moment => -speed gain decay (path moment))
    (fun moment member => (moves moment member.1).neg.continuousAt.continuousWithinAt)
    (fun moment member => (moves moment member.1).neg.hasDerivWithinAt) (neg_le_neg begins.ge)
    (fun moment => hasDerivAt_const moment (-start)) (fun moment _ same => ?_)
    ⟨time_nonneg, le_rfl⟩)
  rw [neg_inj.1 same]
  linarith

end Transformer.TwoBases.TwoRoads
