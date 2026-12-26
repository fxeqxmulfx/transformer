module

public import Transformer.TwoBases.SelfFedWallRun

/-!
# How long a small clock waits on a road with walls

Source: `experiments/capri_milli_mixed/README.md`, §§ *Why the switch is so sharp* and *What makes
the clock grow by its share*, on the runs of `SelfFedWallRun.lean`.

* `share_wait`: over a leg on which the share stays under `bound`, the time, in the clock of the
  pace, is at least `(1 − bound) (1 / start − 1 / finish) / gain`. So a small clock waits as long as
  its share is small, as in `wait_ge` of `SelfFed.lean`.
* `share_lt_of_early`: so before that time the share is under `bound`, with nothing asked of the way
  there but a share above 0.

**Seed 4 does not wait like this.** At the gain 0.45 a thousand updates the theorem asks for 211,000
updates from a share of 0.86% to one of 7.4%, and seed 4 took 50,000. So under a share of 5% the
network does not follow this law.
-/

@[expose] public section

namespace Transformer.TwoBases

open Set

variable {gain ratio : ℝ} {pace elapsed share : ℝ → ℝ}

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

/-- **Before that time the share is still under `bound`.** -/
theorem share_lt_of_early (h : IsPaced (shareDrift gain ratio) pace share) (hgain : 0 ≤ gain)
    (hratio : 0 ≤ ratio) (hpace : ∀ t, 0 ≤ t → 0 ≤ pace t)
    (helapsed : ∀ t, 0 ≤ t → HasDerivAt elapsed (pace t) t) {first last bound : ℝ}
    (hfirst : 0 ≤ first) (hlast : first ≤ last) (hbound : bound < 1)
    (hpositive : ∀ t ∈ Icc first last, 0 < share t) (hstart : share first < bound)
    (hearly : gain * (elapsed last - elapsed first) < (1 - bound) * (1 / share first - 1 / bound)) :
    share last < bound := by
  by_contra hnot
  have hcontinuous : ContinuousOn share (Icc first last) := fun t ht =>
    (h t (hfirst.trans ht.1)).continuousAt.continuousWithinAt
  -- The first time at which the share is `bound` or more.
  obtain ⟨arrival, ⟨harrival, habove⟩, hleast⟩ :=
    (isCompact_Icc.of_isClosed_subset (hcontinuous.preimage_isClosed_of_isClosed isClosed_Icc
      (isClosed_Ici (a := bound))) inter_subset_left).exists_isLeast
        ⟨last, right_mem_Icc.mpr hlast, not_lt.mp hnot⟩
  have hsub : Icc first arrival ⊆ Icc first last := Icc_subset_Icc_right harrival.2
  have hexact : share arrival = bound := by
    obtain ⟨t, ht, hshare⟩ := intermediate_value_Icc harrival.1 (hcontinuous.mono hsub)
      ⟨hstart.le, habove⟩
    rwa [le_antisymm ht.2 (hleast ⟨hsub ht, hshare.ge⟩)] at hshare
  have hwait := share_wait h hgain hratio hpace helapsed hfirst harrival.1 hbound fun t ht =>
    ⟨hpositive t (hsub ht), by
      rcases ht.2.eq_or_lt with rfl | hlt
      · exact hexact.le
      · exact (not_le.mp fun hle => absurd (hleast ⟨hsub ht, hle⟩) (not_le.mpr hlt)).le⟩
  have hmonotone : MonotoneOn elapsed (Icc first last) :=
    monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _)
      (fun t ht => (helapsed t (hfirst.trans ht.1)).continuousAt.continuousWithinAt)
      (fun t ht => (helapsed t (hfirst.trans (interior_subset ht).1)).hasDerivWithinAt)
      fun t ht => hpace t (hfirst.trans (interior_subset ht).1)
  have hlate := mul_le_mul_of_nonneg_left
    (hmonotone harrival (right_mem_Icc.mpr hlast) harrival.2) hgain
  rw [hexact] at hwait
  linarith

/-- **From a share of 1% the clock is still under 2% after 100,000 updates**, at the gain 0.45 a
thousand updates and the ratio 0.17 that were fitted to seed 4, and `share_wait` then puts it under
1.86%. -/
example : ∃ share : ℝ → ℝ, IsPaced (shareDrift (45 / 100) (17 / 100)) (fun _ => 1) share ∧
    share 0 = 1 / 100 ∧ (∀ t ∈ Icc (0 : ℝ) 100, share t < 2 / 100) ∧
      98 / 100 * (100 - 1 / share 100) ≤ 45 := by
  obtain ⟨share, hstart, hrun, hrange⟩ := exists_share_run (45 / 100) (ratio := 17 / 100)
    (by norm_num) (start := 1 / 100) (by norm_num) (by norm_num)
  have hsmall : ∀ t ∈ Icc (0 : ℝ) 100, share t < 2 / 100 := fun t ht =>
    share_lt_of_early (elapsed := id) hrun (by norm_num) (by norm_num) (fun _ _ => zero_le_one)
      (fun t _ => hasDerivAt_id t) le_rfl ht.1 (by norm_num) (fun t _ => (hrange t).1)
      (by rw [hstart]; norm_num) (by
        rw [hstart, id, id]
        linarith [ht.2,
          show ((1 : ℝ) - 2 / 100) * (1 / (1 / 100) - 1 / (2 / 100)) = 49 by norm_num])
  have hwait := share_wait (elapsed := id) hrun (by norm_num) (by norm_num) (fun _ _ => zero_le_one)
    (fun t _ => hasDerivAt_id t) le_rfl (last := 100) (by norm_num) (bound := 2 / 100) (by norm_num)
    fun t ht => ⟨(hrange t).1, (hsmall t ht).le⟩
  refine ⟨share, hrun, hstart, hsmall, ?_⟩
  rw [hstart] at hwait
  norm_num at hwait ⊢
  linarith

end Transformer.TwoBases
