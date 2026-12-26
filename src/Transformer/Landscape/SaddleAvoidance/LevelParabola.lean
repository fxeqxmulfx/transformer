module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Pow

/-!
# Saddle avoidance — a function that falls and bends little while it is low

`le_parabola_of_level`: a function of the time starts at most at a level and falls. Whenever it is
at most at the level, its second derivative is at most `bend * pull`, for the speed `pull` at the
start. Then it is below the parabola with this second derivative up to the time `2 / bend`, where
the parabola comes back to its start. Nothing is asked about the second derivative above the level.

`LevelStep` applies this to a loss along the ray against its gradient.
-/

@[expose] public section

open Filter Set
open scoped Topology

namespace Transformer.Landscape.SaddleAvoidance

/-- **Below the level the parabola wins.** A function of the time starts at most at `level` and
falls at the speed `pull`. Up to the time `last`, whenever it is at most `level`, its
second derivative is at most `bend * pull`. Then it is below the parabola with this second
derivative up to the time `2 / bend`. -/
theorem le_parabola_of_level {height slope curve : ℝ → ℝ} {level bend pull last : ℝ}
    (first : ∀ time, HasDerivAt height (slope time) time)
    (second : ∀ time, HasDerivAt slope (curve time) time) (start : height 0 ≤ level)
    (falls : slope 0 = -pull) (pull_pos : 0 < pull)
    (bent : ∀ time ∈ Icc 0 last, height time ≤ level → curve time ≤ bend * pull)
    (last_nonneg : 0 ≤ last) (short : last * bend ≤ 2) :
    height last ≤ height 0 - pull * last * (1 - last * bend / 2) := by
  have continuous : Continuous height := continuous_iff_continuousAt.mpr fun time =>
    (first time).continuousAt
  have below {time : ℝ} (time_nonneg : 0 ≤ time) (time_le : time ≤ last)
      (low : ∀ earlier ∈ Icc 0 time, height earlier ≤ level) :
      height time ≤ height 0 - pull * time * (1 - time * bend / 2) := by
    have speed : AntitoneOn (fun moment => slope moment - bend * pull * moment) (Icc 0 time) := by
      refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 time)
        (f' := fun moment => curve moment - bend * pull * 1)
        (fun moment _ => ((second moment).continuousAt.sub (by fun_prop)).continuousWithinAt)
        (fun moment _ => ((second moment).sub
          ((hasDerivAt_id moment).const_mul (bend * pull))).hasDerivWithinAt)
        fun moment inside => ?_
      linarith [bent moment ⟨(interior_subset inside).1,
        (interior_subset inside).2.trans time_le⟩ (low moment (interior_subset inside))]
    have fall : AntitoneOn (fun moment => height moment + pull * moment -
        bend * pull / 2 * moment ^ 2) (Icc 0 time) := by
      refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 time)
        (f' := fun moment => slope moment + pull * 1 - bend * pull / 2 * (2 * moment))
        (fun moment _ => ((first moment).continuousAt.add (by fun_prop)).sub
          (by fun_prop) |>.continuousWithinAt)
        (fun moment _ => (((first moment).add ((hasDerivAt_id moment).const_mul pull)).sub
          (by simpa using (hasDerivAt_pow 2 moment).const_mul (bend * pull / 2))).hasDerivWithinAt)
        fun moment inside => ?_
      have := speed (left_mem_Icc.mpr time_nonneg) (interior_subset inside)
        (interior_subset inside).1
      simp only [falls, mul_zero, sub_zero] at this
      linarith
    have := fall (left_mem_Icc.mpr time_nonneg) (right_mem_Icc.mpr time_nonneg) time_nonneg
    simp only at this
    linarith
  refine below last_nonneg le_rfl ?_
  by_contra leaves
  push Not at leaves
  set out := {time ∈ Icc 0 last | level < height time}
  have some : out.Nonempty := leaves.imp fun time h => ⟨h.1, h.2⟩
  have bounded : BddBelow out := ⟨0, fun time h => h.1.1⟩
  have exit_nonneg : 0 ≤ sInf out := le_csInf some fun time h => h.1.1
  have before {time : ℝ} (time_nonneg : 0 ≤ time) (early : time < sInf out) :
      height time ≤ level := by
    by_contra high
    have some' := some
    obtain ⟨other, inside⟩ := some'
    exact early.not_ge (csInf_le bounded
      ⟨⟨time_nonneg, early.le.trans ((csInf_le bounded inside).trans inside.1.2)⟩, not_le.mp high⟩)
  have exit_low : height (sInf out) ≤ level := by
    rcases exit_nonneg.eq_or_lt with zero | positive
    · rwa [← zero]
    · refine le_of_tendsto ((continuous.tendsto _).mono_left nhdsWithin_le_nhds)
        (Filter.mem_of_superset (Ioo_mem_nhdsLT positive) fun time h => before h.1.le h.2)
  have later : ∀ᶠ time in 𝓝[>] sInf out, height time < level := by
    rcases exit_nonneg.eq_or_lt with zero | positive
    · rw [← zero]
      have slopes := (first 0).tendsto_slope_zero_right
      filter_upwards [slopes.eventually_lt_const (show slope 0 < 0 by linarith),
        self_mem_nhdsWithin] with time negative (time_pos : 0 < time)
      rw [zero_add, smul_eq_mul] at negative
      have := (mul_neg_iff.mp negative).resolve_right fun h =>
        (inv_pos.mpr time_pos).not_gt h.1
      linarith [this.2]
    · have inside : sInf out < last := by
        obtain ⟨other, member⟩ := some
        refine lt_of_le_of_ne ((csInf_le bounded member).trans member.1.2) fun same => ?_
        have : other = sInf out :=
          le_antisymm (member.1.2.trans same.ge) (csInf_le bounded member)
        exact exit_low.not_gt (this ▸ member.2)
      have parabola := below exit_nonneg inside.le fun time h => by
        rcases h.2.eq_or_lt with same | early
        · rwa [same]
        · exact before h.1 early
      have room : 0 < 1 - sInf out * bend / 2 := by
        rcases le_or_gt bend 0 with flat | bends
        · nlinarith
        · nlinarith
      have := mul_pos (mul_pos pull_pos positive) room
      exact nhdsWithin_le_nhds
        ((continuous.tendsto _).eventually_lt_const (show height (sInf out) < level by linarith))
  obtain ⟨bound, above, calm⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp later
  obtain ⟨time, member, near⟩ := exists_lt_of_csInf_lt some above
  rcases (csInf_le bounded member).eq_or_lt with same | after
  · exact exit_low.not_gt (same ▸ member.2)
  · exact (calm ⟨after, near⟩ : height time < level).not_gt member.2

/-- The parabola `(time - 1) ^ 2`, with the level of its start: it bends as much as allowed, and at
the time `2 / bend = 2` it is back at the level. -/
example := le_parabola_of_level (height := fun time => (time - 1) ^ 2) (level := 1) (bend := 1)
  (pull := 2) (last := 2) (slope := fun time => 2 * (time - 1)) (curve := fun _ => 2)
  (fun time => by simpa using ((hasDerivAt_id' time).sub_const 1).fun_pow 2)
  (fun time => by simpa using ((hasDerivAt_id' time).sub_const 1).const_mul 2) (by norm_num)
  (by norm_num) two_pos (fun _ _ => by norm_num) two_pos.le (by norm_num)

end Transformer.Landscape.SaddleAvoidance
