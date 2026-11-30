import CapriNanoGrid.CheckpointBounds

/-!
# A signed-margin deadline from AdamW transport

One exact-gradient update at a surrogate state measures the local
model defect. A separate bound compares that update with the
update at another state in an invariant region.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriMini

noncomputable section

variable {X C : Type*} [Fintype X] [Nonempty X] [Fintype C]

/-- A strictly positive joint margin suffices even with a witness
whose signed mean projection is negative. -/
theorem discovered_of_projectionMargin_pos (z : X → C → ℝ) (v : C → ℝ)
    (hm : 0 < projectionMargin z v) : Discovered z := by
  let D := ∑ c, v c ^ 2
  have hD : 0 ≤ D := by unfold D; positivity
  have hp : meanProjection z v ^ 2 ≤ coherentEnergy z * D :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (quotientMean z) v
  change 0 < 2 * meanProjection z v ^ 2 - D * totalLogitEnergy z at hm
  have hE : totalLogitEnergy z = coherentEnergy z + residualEnergy z :=
    aligned_energy_eq z
  have hgap : 0 < D * (coherentEnergy z - residualEnergy z) := by
    rw [hE] at hm
    linarith only [hm, hp]
  have hr : 0 ≤ residualEnergy z := by unfold residualEnergy; positivity
  have hg := pos_of_mul_pos_right hgap hD
  exact ⟨by linarith only [hr, hg], by linarith only [hg]⟩

example : Discovered (fun _ _ : Fin 1 => (2 : ℝ)) :=
  discovered_of_projectionMargin_pos _ (fun _ => -1)
    (by norm_num [projectionMargin, meanProjection, quotientMean, totalLogitEnergy])

/-- Lower error bound relative to the surrogate's margin at each step.
The next bound transports old error and adds the new local defect. -/
def marginErrorFloor (factor defect allowance : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => factor t * marginErrorFloor factor defect allowance t + defect t - allowance t

variable {cfg : RunConfig}

/-- A deadline for the scheduled exact-real AdamW updates from an
independent surrogate and an invariant transport bound. The local
defect is measured by an AdamW trial starting at the surrogate,
with both the weights and the optimizer state of that surrogate. -/
theorem seeded_discovery_by_margin_drift (profile : RunState cfg → X → C → ℝ) (v : C → ℝ)
    (surrogate : ℕ → RunState cfg) (region : ℕ → RunState cfg → Prop)
    (factor defect allowance : ℕ → ℝ) (horizon : ℕ)
    (hinit : initial cfg = some (surrogate 0)) (hregion : region 0 (surrogate 0))
    (hfactor : ∀ t < horizon, 0 ≤ factor t)
    (htrial : ∀ t < horizon, ∃ trial, step t (surrogate t) = some trial ∧
      defect t ≤ projectionMargin (profile trial) v - projectionMargin (profile (surrogate (t + 1))) v)
    (hstep : ∀ t < horizon, ∀ s, region t s →
      ∃ s', step t s = some s' ∧ region (t + 1) s')
    (htransport : ∀ t < horizon, ∀ s s' trial, region t s →
      step t s = some s' → step t (surrogate t) = some trial →
      factor t * (projectionMargin (profile s) v - projectionMargin (profile (surrogate t)) v) -
        allowance t ≤ projectionMargin (profile s') v - projectionMargin (profile trial) v)
    (hfloor : 0 < projectionMargin (profile (surrogate horizon)) v +
      marginErrorFloor factor defect allowance horizon) :
    ∃ s, run cfg horizon = some s ∧ Discovered (profile s) := by
  have hbound : ∀ t ≤ horizon, ∃ s, run cfg t = some s ∧ region t s ∧
      marginErrorFloor factor defect allowance t ≤
        projectionMargin (profile s) v - projectionMargin (profile (surrogate t)) v := by
    intro t
    induction t with
    | zero => intro _; exact ⟨surrogate 0, hinit, hregion, by simp [marginErrorFloor]⟩
    | succ t ih =>
      intro ht
      have hlt : t < horizon := by omega
      obtain ⟨s, hr, hreg, hb⟩ := ih hlt.le
      obtain ⟨s', hs, hreg'⟩ := hstep t hlt s hreg
      obtain ⟨trial, htr, hd⟩ := htrial t hlt
      have htrans := htransport t hlt s s' trial hreg hs htr
      have hmul := mul_le_mul_of_nonneg_left hb (hfactor t hlt)
      refine ⟨s', ?_, hreg', ?_⟩
      · change (run cfg t).bind (step t) = some s'
        rw [hr, Option.bind_some, hs]
      · rw [marginErrorFloor]
        linarith only [hmul, hd, htrans]
  obtain ⟨s, hs, -, hb⟩ := hbound horizon le_rfl
  exact ⟨s, hs, discovered_of_projectionMargin_pos _ v (by linarith only [hfloor, hb])⟩

open Classical in
example {s₀ s₁ : RunState cfg} (hinit : initial cfg = some s₀)
    (hstep : step 0 s₀ = some s₁) (hchange : s₁ ≠ s₀) :
    ∃ s, run cfg 1 = some s ∧ Discovered (fun _ _ : Fin 1 => if s = s₀ then (0 : ℝ) else 1) := by
  classical
  let profile (s : RunState cfg) (_ _ : Fin 1) : ℝ := if s = s₀ then 0 else 1
  let region (t : ℕ) (s : RunState cfg) := s = if t = 0 then s₀ else s₁
  have hm : projectionMargin (profile s₁) (fun _ => 1) = 1 := by
    norm_num [profile, hchange, projectionMargin, meanProjection, quotientMean, totalLogitEnergy]
  have hzero : projectionMargin (profile s₀) (fun _ => 1) = 0 := by
    norm_num [profile, projectionMargin, meanProjection, quotientMean, totalLogitEnergy]
  apply seeded_discovery_by_margin_drift profile (fun _ => 1) (fun _ => s₀) region
    (fun _ => 1) (fun _ => 1) (fun _ => 0) 1 hinit
  · simp [region]
  · intro _ _
    norm_num
  · intro t ht
    have : t = 0 := by omega
    exact ⟨s₁, this ▸ hstep, by rw [hm, hzero]; norm_num⟩
  · intro t ht s hreg
    have : t = 0 := by omega
    subst t
    have hstate : s = s₀ := by simpa [region] using hreg
    subst s
    exact ⟨s₁, hstep, by simp [region]⟩
  · intro t ht s s' trial hreg hs htrial
    have : t = 0 := by omega
    subst t
    have hstate : s = s₀ := by simpa [region] using hreg
    subst s
    have : s' = trial := Option.some.inj (hs.symm.trans htrial)
    subst trial
    simp
  · rw [hzero]
    norm_num [marginErrorFloor]

end

end Transformer.Grokking.FiniteRecovery.CapriNano
