module

public import Transformer.Grokking.AdamW.ScheduledConvergence
public import Mathlib.Analysis.Convex.Topology

/-!
# Limits of decayed averages under perturbations

Source: `review/flat_spectrum.md`, *Rate-independent balance on the periodic sampler*.
An infinite total gain removes the initial displacement. If the moving
targets approach points in a closed convex set, every weight limit belongs
to that set.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter Set
open scoped Topology

/-- A limit of decayed averages stays in the closed convex hull of the
reference targets when the target errors vanish and the total gain diverges. -/
theorem limit_mem_of_scheduled_averages {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {K : Set E} (hclosed : IsClosed K) (hconvex : Convex ℝ K)
    {gain : ℕ → ℝ} {x actual reference : ℕ → E} {limit : E}
    (hgain : ∀ t, gain t ∈ Icc 0 1) (hsum : ¬ Summable gain)
    (hreference : ∀ t, reference t ∈ K)
    (herror : Tendsto (fun t => ‖actual t - reference t‖) atTop (𝓝 0))
    (hstep : ∀ t, x (t + 1) = (1 - gain t) • x t + gain t • actual t)
    (hx : Tendsto x atTop (𝓝 limit)) : limit ∈ K := by
  let y : ℕ → E := Nat.rec (reference 0)
    (fun t prev => (1 - gain t) • prev + gain t • reference t)
  have hy (t : ℕ) : y t ∈ K := by
    induction t with
    | zero => exact hreference 0
    | succ t ih =>
      exact hconvex ih (hreference t) (sub_nonneg.mpr (hgain t).2) (hgain t).1
        (sub_add_cancel 1 (gain t))
  have habs : Tendsto (fun t => ‖x t - y t‖) atTop (𝓝 0) := by
    apply tendsto_of_scheduled_contraction hgain hsum (fun _ => norm_nonneg _) herror
    intro t
    have hy' : y (t + 1) = (1 - gain t) • y t + gain t • reference t := rfl
    rw [hstep, hy', add_sub_add_comm, ← smul_sub, ← smul_sub]
    simpa only [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hgain t).1,
      abs_of_nonneg (sub_nonneg.mpr (hgain t).2)] using
        norm_add_le ((1 - gain t) • (x t - y t)) (gain t • (actual t - reference t))
  have hd : Tendsto (fun t => x t - y t) atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr habs
  have hlim : Tendsto y atTop (𝓝 limit) := by
    simpa only [sub_zero, sub_sub_cancel] using hx.sub hd
  exact hclosed.mem_of_tendsto hlim (Eventually.of_forall hy)

example : (3 : ℝ) ∈ Icc 0 4 := by
  apply limit_mem_of_scheduled_averages isClosed_Icc (convex_Icc 0 4)
    (gain := fun _ => 1 / 2) (x := fun _ => 3) (actual := fun _ => 3) (reference := fun _ => 3)
  · intro t
    constructor <;> norm_num
  · intro h
    exact (by norm_num : (1 / 2 : ℝ) ≠ 0) ((summable_const_iff _).mp h)
  · intro t
    constructor <;> norm_num
  · simpa only [sub_self, norm_zero] using (tendsto_const_nhds (x := (0 : ℝ)))
  · intro t
    norm_num [smul_eq_mul]
  · exact tendsto_const_nhds

end Transformer.Grokking.AdamW
