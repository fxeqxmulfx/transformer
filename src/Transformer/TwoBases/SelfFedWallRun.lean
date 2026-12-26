module

public import Transformer.Landscape.GlobalFlow.Interval
public import Transformer.TwoBases.Pace
public import Transformer.TwoBases.SelfFedWallShare

/-!
# A run of the clock on a road with walls, and how long it waits

Source: `experiments/capri_milli_mixed/README.md`, § *What makes the clock grow by its share*, on
the drift of `SelfFedWallDrift.lean`: the log of the clock over the table goes at `gain · share ·
overShare ratio share`, so the clock's share of the margin goes at `shareDrift`.

* `exists_share_run`: from every share between 0 and `1 / (1 + ratio)` there is a run for all times,
  and it stays there.
* `share_wait`: over a leg on which the share stays under `bound`, the time, in the clock of the
  pace, is at least `(1 − bound) (1 / start − 1 / finish) / gain`. So a small clock waits as long as
  its share is small, as in `wait_ge` of `SelfFed.lean`, where products of two factors under right
  labels have a line in the logs (`IsBlurred.even_law`).
* `IsPaced.rises_where_other_rises`: along any law of the share alone, whatever its form, two runs
  at one share both rise or neither does.

**Seed 4 against the two.** From a share of 0.86% to one of 7.4% at the gain 0.45 a thousand updates
the wait is 210,000 updates, and seed 4 took 50,000. So under a share of 5% the network does not
follow this law. And seed 4 rises through a share of 35% some 21,000 updates after 100,000, while
its model of 100,000 with the clock made larger by hand falls from 35% to 17% in the first 1,000. So
it follows no law of the share alone in every state, neither this one nor that of `SelfFed.lean`.
-/

@[expose] public section

namespace Transformer.TwoBases

open Set

variable {gain ratio : ℝ} {pace elapsed share : ℝ → ℝ}

/-- The rate of the share, `share (1 − share)` times that of its log odds. -/
noncomputable def shareDrift (gain ratio share : ℝ) : ℝ :=
  share * (1 - share) * (gain * share * overShare ratio share)

/-- A run of the log odds is one of the share. -/
theorem hasDerivAt_share_of_balance {clock table : ℝ → ℝ} {rate time : ℝ}
    (hclock : 0 < clock time) (htable : 0 < table time)
    (hclockRun : DifferentiableAt ℝ clock time) (htableRun : DifferentiableAt ℝ table time)
    (h : HasDerivAt (fun time => Real.log (clock time) - Real.log (table time)) rate time) :
    HasDerivAt (fun time => clock time / (clock time + table time))
      (clock time / (clock time + table time) * (1 - clock time / (clock time + table time)) * rate)
      time := by
  have hlogs := (hclockRun.hasDerivAt.log hclock.ne').sub (htableRun.hasDerivAt.log htable.ne')
  rw [h.unique hlogs]
  refine (hclockRun.hasDerivAt.div (hclockRun.hasDerivAt.add htableRun.hasDerivAt)
    (add_pos hclock htable).ne').congr_deriv ?_
  have hsum : clock time + table time ≠ 0 := (add_pos hclock htable).ne'
  simp only [Pi.add_apply]
  field_simp
  ring

lemma locallyLipschitz_shareDrift (hratio : 0 < ratio) :
    LocallyLipschitz (shareDrift gain ratio) := by
  have hbelow : ∀ share : ℝ, (ratio * share ^ 2 + (1 - share) ^ 2) ^ 2 ≠ 0 := fun share => by
    refine pow_ne_zero 2 (ne_of_gt ?_)
    rcases eq_or_ne share 0 with rfl | hshare
    · norm_num
    · positivity
  have : ContDiff ℝ 1 (shareDrift gain ratio) := by
    unfold shareDrift overShare
    refine ContDiff.mul (by fun_prop) (ContDiff.mul (by fun_prop) (ContDiff.div (by fun_prop)
      (by fun_prop) hbelow))
  exact this.locallyLipschitz

/-- **From every share there is a run**, up to the share where the wall is the least steep. -/
theorem exists_share_run (gain : ℝ) (hratio : 0 < ratio) {start : ℝ} (hstart : 0 < start)
    (hlt : start < 1 / (1 + ratio)) : ∃ share : ℝ → ℝ, share 0 = start ∧
      IsPaced (shareDrift gain ratio) (fun _ => 1) share ∧
      ∀ t, 0 < share t ∧ share t < 1 / (1 + ratio) := by
  have hzero : shareDrift gain ratio 0 = 0 := by simp [shareDrift]
  have hlast : shareDrift gain ratio (1 / (1 + ratio)) = 0 := by
    have : 1 - (1 + ratio) * (1 / (1 + ratio)) = 0 := by
      field_simp
      ring
    rw [shareDrift, overShare, this]
    simp
  obtain ⟨share, hshare, hrun⟩ := Landscape.GlobalFlow.exists_global_Icc
    (locallyLipschitz_shareDrift (gain := gain) hratio) hzero hlast ⟨hstart.le, hlt.le⟩
  refine ⟨share, hshare, fun t _ => by simpa using (hrun t).1, fun t => ⟨?_, ?_⟩⟩
  · refine lt_of_le_of_ne (hrun t).2.1 fun ht => hstart.ne ?_
    have := Landscape.GlobalFlow.eq_of_hasDerivAt (locallyLipschitz_shareDrift hratio)
      (f := fun s => share (s + t)) (g := fun _ => 0)
      (fun s => by simpa using ((hrun (s + t)).1.comp_add_const s t))
      (fun s => by rw [hzero]; exact hasDerivAt_const s 0) (by simpa using ht.symm)
    simpa [hshare] using (congrFun this (-t)).symm
  · refine lt_of_le_of_ne (hrun t).2.2 fun ht => hlt.ne ?_
    have := Landscape.GlobalFlow.eq_of_hasDerivAt (locallyLipschitz_shareDrift hratio)
      (f := fun s => share (s + t)) (g := fun _ => 1 / (1 + ratio))
      (fun s => by simpa using ((hrun (s + t)).1.comp_add_const s t))
      (fun s => by rw [hlast]; exact hasDerivAt_const s _) (by simpa using ht)
    simpa [hshare] using congrFun this (-t)

/-- **A small clock waits as long as its share is small.** On a leg on which the share stays above 0
and under `bound`, the time in the clock of the pace is at least `(1 − bound)` times what the
inverse of the share falls by, over the gain. -/
theorem share_wait (h : IsPaced (shareDrift gain ratio) pace share) (hgain : 0 ≤ gain)
    (hratio : 0 ≤ ratio) (hpace : ∀ t, 0 ≤ t → 0 ≤ pace t)
    (helapsed : ∀ t, 0 ≤ t → HasDerivAt elapsed (pace t) t) {first last bound : ℝ}
    (hfirst : 0 ≤ first) (hlast : first ≤ last) (hbound : bound < 1)
    (hrange : ∀ t ∈ Icc first last, 0 < share t ∧ share t ≤ bound) :
    (1 - bound) * (1 / share first - 1 / share last) ≤ gain * (elapsed last - elapsed first) := by
  have hrest : 0 < 1 - bound := sub_pos.mpr hbound
  -- `1 / share + gain / (1 − bound) · elapsed` never falls.
  have hderiv : ∀ t ∈ Icc first last, HasDerivAt
      (fun t => (share t)⁻¹ + gain / (1 - bound) * elapsed t)
      (-(pace t * shareDrift gain ratio (share t)) / share t ^ 2 + gain / (1 - bound) * pace t)
      t := fun t ht => by
    have := (h t (hfirst.trans ht.1)).inv (hrange t ht).1.ne'
    exact this.add ((helapsed t (hfirst.trans ht.1)).const_mul _)
  have hmonotone : MonotoneOn (fun t => (share t)⁻¹ + gain / (1 - bound) * elapsed t)
      (Icc first last) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _)
      (fun t ht => (hderiv t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hderiv t (interior_subset ht)).hasDerivWithinAt) fun t ht => ?_
    obtain ⟨hpos, hle⟩ := hrange t (interior_subset ht)
    have hlt : share t < 1 := hle.trans_lt hbound
    have hown : 0 < 1 - share t := sub_pos.mpr hlt
    have hover := mul_le_mul_of_nonneg_left (overShare_le hratio hpos.le hlt) hown.le
    have hfast : (1 - share t) * overShare ratio (share t) ≤ 1 / (1 - bound) := by
      refine hover.trans ?_
      rw [show (1 - share t) * (1 / (1 - share t) ^ 2) = 1 / (1 - share t) by field_simp]
      gcongr
    have hform : pace t * shareDrift gain ratio (share t) / share t ^ 2 =
        pace t * gain * ((1 - share t) * overShare ratio (share t)) := by
      rw [shareDrift]
      field_simp
    have := mul_le_mul_of_nonneg_left hfast
      (mul_nonneg (hpace t (hfirst.trans (interior_subset ht).1)) hgain)
    rw [neg_div, hform]
    linarith [show pace t * gain * (1 / (1 - bound)) = gain / (1 - bound) * pace t by ring]
  have := hmonotone (left_mem_Icc.mpr hlast) (right_mem_Icc.mpr hlast) hlast
  simp only at this
  rw [one_div, one_div, ← le_div_iff₀' hrest, mul_div_right_comm]
  linarith

/-- **No law of the share alone lets it fall where it rises.** Two runs along one field that pass
through the same share, at any two times, both rise there or neither does. -/
theorem IsPaced.rises_where_other_rises {field : ℝ → ℝ} {otherPace other : ℝ → ℝ}
    (h : IsPaced field pace share) (hother : IsPaced field otherPace other) {time otherTime : ℝ}
    (htime : 0 ≤ time) (hotherTime : 0 ≤ otherTime) (hpace : 0 < pace time)
    (hotherPace : 0 < otherPace otherTime) (hsame : share time = other otherTime)
    (hrises : 0 < deriv share time) : 0 < deriv other otherTime := by
  rw [(h time htime).deriv, smul_eq_mul, hsame, mul_pos_iff_of_pos_left hpace] at hrises
  rw [(hother otherTime hotherTime).deriv, smul_eq_mul]
  exact mul_pos hotherPace hrises

/-- A run at the gain 0.45 and the ratio 0.17 of seed 4 from a share of 1%, over its first 100,000
updates. -/
example : ∃ share : ℝ → ℝ, share 0 = 1 / 100 ∧
    (1 - 1 / (1 + 17 / 100)) * (1 / share 0 - 1 / share 100) ≤ 45 / 100 * ((100 : ℝ) - 0) := by
  obtain ⟨share, hstart, hrun, hrange⟩ := exists_share_run (45 / 100) (ratio := 17 / 100)
    (by norm_num) (start := 1 / 100) (by norm_num) (by norm_num)
  exact ⟨share, hstart, share_wait hrun (by norm_num) (by norm_num) (fun _ _ => zero_le_one)
    (fun t _ => hasDerivAt_id t) le_rfl (by norm_num) (by norm_num)
    fun t _ => ⟨(hrange t).1, (hrange t).2.le⟩⟩

/-- A clock that grows as `1 + t` beside a table of 1. -/
example : HasDerivAt (fun time : ℝ => (1 + time) / (1 + time + 1))
    ((1 + 0) / (1 + 0 + 1) * (1 - (1 + 0) / (1 + 0 + 1)) * 1) 0 :=
  hasDerivAt_share_of_balance (clock := fun time => 1 + time) (table := fun _ => 1) (by norm_num)
    one_pos (by fun_prop) (by fun_prop) (by
      simpa using ((hasDerivAt_id (0 : ℝ)).const_add 1).log (by norm_num))

/-- The runs `e^t` and `2 e^t` of one field at the times when both are 2. -/
example : 0 < deriv (fun t => 2 * Real.exp t) 0 :=
  IsPaced.rises_where_other_rises (field := fun x => x) (pace := fun _ => 1) (share := Real.exp)
    (otherPace := fun _ => 1) (time := Real.log 2)
    (fun t _ => (Real.hasDerivAt_exp t).congr_deriv (by simp))
    (fun t _ => ((Real.hasDerivAt_exp t).const_mul 2).congr_deriv (by simp))
    (Real.log_nonneg one_le_two) le_rfl one_pos one_pos
    (by rw [Real.exp_log two_pos, Real.exp_zero, mul_one]) (by
      rw [Real.deriv_exp]
      positivity)

end Transformer.TwoBases
