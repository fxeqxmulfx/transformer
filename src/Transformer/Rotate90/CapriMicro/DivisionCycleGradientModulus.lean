module

public import Transformer.Rotate90.CapriMicro.DivisionCycleLimits
public import Mathlib.Topology.UniformSpace.HeineCantor

/-!
# Uniform gradient control from continuity on a compact weight region

Source: `review/flat_spectrum.md`, *Continuity on the native attraction ball*.
A finite table over the batch phases and parameter coordinates gives
one modulus of continuity for the entire recurring gradient stream.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set Filter
open scoped Topology

/-- The scalar minibatch gradient of a frozen cycle. -/
noncomputable def divisionCycleGradient (w : Weights 8 16 4) (batch : ℕ → List (Fin 9312))
    (i : Coordinate 8 16 4) (t : ℕ) : ℝ :=
  divisionBatchGradient CapriMini.epsilon w (batch t) i

/-- A modulus for the gradient discrepancies, with limit zero at zero. -/
structure IsDivisionCycleModulus (modulus : ℝ → ℝ) : Prop where
  continuousAt_zero : ContinuousAt modulus 0
  value_zero : modulus 0 = 0
  monotone : Monotone modulus

theorem IsDivisionCycleModulus.linear {L : ℝ} (hL : 0 ≤ L) :
    IsDivisionCycleModulus (fun x => L * x) :=
  ⟨by fun_prop, mul_zero _, fun _ _ h => mul_le_mul_of_nonneg_left h hL⟩

theorem IsDivisionCycleModulus.tendsto_zero {modulus : ℝ → ℝ}
    (h : IsDivisionCycleModulus modulus) : Tendsto modulus (𝓝 0) (𝓝 0) := by
  simpa only [h.value_zero] using h.continuousAt_zero.tendsto

private theorem cycle_batch_at_mod {p : ℕ} {batch : ℕ → List (Fin 9312)}
    (hb : Function.Periodic batch p) (t : ℕ) : batch t = batch (t % p) := by
  have h : batch (t % p + (t / p) * p) = batch (t % p) := hb.nat_mul (t / p) (t % p)
  rwa [Nat.mul_comm (t / p) p, Nat.mod_add_div] at h

/-- Continuous recurring batch gradients on a compact set have a common
magnitude bound and a common modulus, uniform in phases and coordinates. -/
theorem divisionCycleGradient_exists_modulus {U : Set (Weights 8 16 4)} (hU : IsCompact U)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hcont : ∀ r < p, ContinuousOn (fun w => divisionBatchGradient CapriMini.epsilon w (batch r)) U) :
    ∃ (B : ℝ) (modulus : ℝ → ℝ), IsDivisionCycleModulus modulus ∧
      (∀ i t w, w ∈ U → |divisionCycleGradient w batch i t| ≤ B) ∧
      ∀ i t w v, w ∈ U → v ∈ U →
        |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v) := by
  let table (w : Weights 8 16 4) (j : Coordinate 8 16 4 × Fin p) :=
    divisionCycleGradient w batch j.1 j.2
  have htable : ContinuousOn table U := by
    apply continuousOn_pi.mpr
    intro j
    exact (continuous_apply j.1).comp_continuousOn (hcont j.2 j.2.isLt)
  obtain ⟨B, hB⟩ := ((hU.image_of_continuousOn htable).image continuous_norm).bddAbove
  have ht (w : Weights 8 16 4) (hw : w ∈ U) : ‖table w‖ ≤ B :=
    hB ⟨table w, ⟨w, hw, rfl⟩, rfl⟩
  let allowance (r : ℝ) : Set ℝ := insert 0
    {err | ∃ w ∈ U, ∃ v ∈ U, dist w v ≤ max r 0 ∧ err = dist (table w) (table v)}
  have hh (r : ℝ) : 0 ∈ allowance r := Or.inl rfl
  have hbounded (r : ℝ) : BddAbove (allowance r) := by
    refine ⟨max 0 (B + B), ?_⟩
    intro e he
    rcases he with he | ⟨w, hw, v, hv, _, heq⟩
    · exact he.le.trans (le_max_left _ _)
    · rw [heq, dist_eq_norm]
      exact (norm_sub_le _ _).trans ((add_le_add (ht w hw) (ht v hv)).trans (le_max_right _ _))
  let modulus (r : ℝ) := sSup (allowance r)
  have hnonneg (r : ℝ) : 0 ≤ modulus r := le_csSup (hbounded r) (hh r)
  have hzero : modulus 0 = 0 := by
    apply le_antisymm _ (hnonneg 0)
    apply csSup_le ⟨0, hh 0⟩
    rintro e (he | ⟨w, _, v, _, hdist, heq⟩)
    · exact he.le
    · rw [max_self] at hdist
      rw [heq, dist_eq_zero.mp (le_antisymm hdist dist_nonneg), dist_self]
  have hmon : Monotone modulus := by
    intro r s hrs
    apply csSup_le ⟨0, hh r⟩
    intro e he
    apply le_csSup (hbounded s)
    rcases he with he | ⟨w, hw, v, hv, hd, hdist⟩
    · exact Or.inl he
    · exact Or.inr ⟨w, hw, v, hv, hd.trans (max_le_max hrs le_rfl), hdist⟩
  have hsmall : ContinuousAt modulus 0 := by
    apply Metric.continuousAt_iff.mpr
    intro ε hε
    have hu := hU.uniformContinuousOn_of_continuous htable
    obtain ⟨δ, hδ, hcontrol⟩ := Metric.uniformContinuousOn_iff_le.mp hu (ε / 2) (by positivity)
    refine ⟨δ, hδ, fun r hr => ?_⟩
    rw [Real.dist_eq, sub_zero] at hr
    rw [hzero, Real.dist_eq, sub_zero, abs_of_nonneg (hnonneg r)]
    have hle : modulus r ≤ ε / 2 := by
      apply csSup_le ⟨0, hh r⟩
      rintro e (he | ⟨w, hw, v, hv, hdist, heq⟩)
      · rw [he]
        positivity
      · rw [heq]
        apply hcontrol w hw v hv
        exact hdist.trans (max_le ((le_abs_self r).trans hr.le) hδ.le)
    exact hle.trans_lt (by linarith only [hε])
  refine ⟨B, modulus, ⟨hsmall, hzero, hmon⟩, ?_, ?_⟩
  · intro i t w hw
    have he : divisionCycleGradient w batch i t = table w (i, ⟨t % p, Nat.mod_lt _ hp⟩) := by
      simp only [table, divisionCycleGradient, cycle_batch_at_mod hperiod t]
    rw [he]
    simpa only [Real.norm_eq_abs] using
      (norm_le_pi_norm (table w) (i, ⟨t % p, Nat.mod_lt _ hp⟩)).trans (ht w hw)
  · intro i t w v hw hv
    let j : Coordinate 8 16 4 × Fin p := (i, ⟨t % p, Nat.mod_lt _ hp⟩)
    have he (x : Weights 8 16 4) : divisionCycleGradient x batch i t = table x j := by
      simp only [table, j, divisionCycleGradient, cycle_batch_at_mod hperiod t]
    rw [he w, he v, ← Real.dist_eq]
    exact ((dist_pi_le_iff (dist_nonneg (x := table w) (y := table v))).mp le_rfl j).trans
      (le_csSup (hbounded _) (Or.inr ⟨w, hw, v, hv, le_max_left _ _, rfl⟩))

example : IsDivisionCycleModulus (fun x => (2 : ℝ) * x) :=
  IsDivisionCycleModulus.linear (by norm_num)

end Transformer.Rotate90.CapriMicro
