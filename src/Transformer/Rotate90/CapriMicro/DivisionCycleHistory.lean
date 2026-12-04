module

public import Transformer.Rotate90.CapriMicro.DivisionCycleGradientModulus
public import Transformer.Grokking.AdamW.PeriodicNormalization

/-!
# Native clocks, variances and step bounds along the continuation

Source: `review/flat_spectrum.md`, *Tracking the periodic AdamW direction at moving weights*.
The original initialized history bounds the variance and determines the clock and step displacement.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW Filter
open scoped Topology

/-- A native continuation is the tail of one initialized scheduled run. -/
theorem divisionContinuation_as_scheduled {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) :
    ∃ full : ℕ → DivisionAdamWState,
      (∀ t, scheduledRun (divisionAdamWExtendedRate rate) t seed = some (full t)) ∧
      ∀ t, s t = full (2000 + t) := by
  choose full hfull using fun t => scheduledRun_total (divisionAdamWExtendedRate rate) t seed
  exact ⟨full, hfull, fun t => Option.some.inj
    ((hpath t).symm.trans ((scheduledRun_tail rate t seed).symm.trans (hfull (2000 + t))))⟩

/-- The original initialized history ensures nonnegative variance on
any continuation, regardless of the rate used for the weight update. -/
theorem divisionContinuation_variance_nonneg {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (i : Coordinate 8 16 4) (t : ℕ) : 0 ≤ ((s t).optimizer i).variance := by
  obtain ⟨full, hfull, hlink⟩ := divisionContinuation_as_scheduled hpath
  obtain ⟨hinit, g, hg⟩ := scheduledRun_scalarHistory hfull i
  have hh := (scalar_scheduled_path_fields (9 / 10) (49 / 50) (1 / 100000000) (1 / 100)
    (divisionAdamWExtendedRate rate) (fun k => (full k).optimizer i) g (2000 + t) hg).2.1
  rw [hlink t, hh, hinit]
  exact second_moment_nonneg _ _ _ (by norm_num) (by norm_num)

/-- Each continuation keeps the clock of the original initialized run. -/
theorem divisionContinuation_clock_eq {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (i : Coordinate 8 16 4) (t : ℕ) : ((s t).optimizer i).clock = 2000 + t := by
  obtain ⟨full, hfull, hlink⟩ := divisionContinuation_as_scheduled hpath
  obtain ⟨hinit, g, hg⟩ := scheduledRun_scalarHistory hfull i
  rw [hlink t, (scalar_scheduled_path_fields (9 / 10) (49 / 50) (1 / 100000000) (1 / 100)
    (divisionAdamWExtendedRate rate) (fun k => (full k).optimizer i) g (2000 + t) hg).2.2,
    hinit]
  change 0 + (2000 + t) = 2000 + t
  exact Nat.zero_add _

/-- A small rate on the native tail bounds a single weight displacement,
using the initialized direction bound and the weights at the anchor. -/
theorem divisionContinuation_step_dist_le {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (anchor : ℕ) (hr : ∀ t ≥ anchor, 0 ≤ rate t ∧ rate t ≤ 1) :
    ∀ t ≥ anchor, dist (s t).weights (s (t + 1)).weights ≤
      (max ‖(s anchor).weights‖ (170 : ℝ) / 100 + 17 / 10) * rate t := by
  obtain ⟨full, hfull, hs⟩ := divisionContinuation_as_scheduled hpath
  let fullRate := divisionAdamWExtendedRate rate
  have hfullRate (t : ℕ) : fullRate (2000 + t) = rate t := by
    simp [fullRate, divisionAdamWExtendedRate]
  have hlegal (t : ℕ) (ht : 2000 + anchor ≤ t) : 0 ≤ fullRate t ∧ fullRate t ≤ 1 := by
    obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le (show 2000 ≤ t by omega)
    rw [hfullRate]
    exact hr j (by omega)
  intro t ht
  have h := scheduledRun_dist_from fullRate full (2000 + anchor) hfull hlegal (2000 + t) (by omega)
  rw [hfullRate, Nat.add_assoc, ← hs t, ← hs (t + 1), ← hs anchor] at h
  exact h

/-- A nonnegative continuation rate tending to zero makes successive
weights approach each other, with the actual initialized AdamW buffers. -/
theorem divisionContinuation_step_dist_tendsto {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (hpos : ∀ t, 0 ≤ rate t) (hrate : Tendsto rate atTop (𝓝 0)) :
    Tendsto (fun t => dist (s t).weights (s (t + 1)).weights) atTop (𝓝 0) := by
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (hrate.eventually_lt_const (by norm_num : (0 : ℝ) < 1))
  let C := max ‖(s cut).weights‖ (170 : ℝ) / 100 + 17 / 10
  refine squeeze_zero' (g := fun t => C * rate t) (Eventually.of_forall fun _ => dist_nonneg) ?_ ?_
  · filter_upwards [eventually_ge_atTop cut] with t ht
    exact divisionContinuation_step_dist_le hpath cut (fun j hj => ⟨hpos j, (hcut j hj).le⟩) t ht
  · simpa only [mul_zero] using hrate.const_mul C

end Transformer.Rotate90.CapriMicro
