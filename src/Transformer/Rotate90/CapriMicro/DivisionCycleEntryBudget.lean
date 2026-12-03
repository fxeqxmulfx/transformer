module

public import Transformer.Rotate90.CapriMicro.DivisionCycleFiniteTracking

/-!
# The native finite entry budget

Source: `review/flat_spectrum.md`, *Continuity on the native attraction ball*.
Strict room in the buffer budget allows a positive displacement bound.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- A strict entry budget allows some positive step bound. -/
theorem divisionCycle_exists_small_entry_step (p : ℕ) (B cap : ℝ)
    (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) {em ev padding budget : ℝ}
    (hem : 0 < em) (hev : 0 < ev) (hpadding : 0 < padding)
    (hbudget : 100 * divisionCycleDirectionError B cap em ev < budget) :
    ∃ step : ℝ, 0 < step ∧ (p : ℝ) * step ≤ padding ∧
      modulus step ≤ em / 10 ∧ 2 * B * (modulus step) ≤ ev / 50 ∧
      100 * divisionCycleDirectionError B cap (em + modulus ((p : ℝ) * step))
        (ev + 2 * B * (modulus ((p : ℝ) * step))) ≤ budget := by
  let error (d : ℝ) := 100 * divisionCycleDirectionError B cap (em + modulus ((p : ℝ) * d))
    (ev + 2 * B * (modulus ((p : ℝ) * d)))
  have hm : ContinuousAt (fun d : ℝ => modulus ((p : ℝ) * d)) 0 := by
    have hm₀ : ContinuousAt modulus ((p : ℝ) * 0) := by
      rw [mul_zero]
      exact hmod.continuousAt_zero
    exact hm₀.comp (by fun_prop : ContinuousAt (fun d : ℝ => (p : ℝ) * d) 0)
  have herror : ContinuousAt error 0 := by
    have hmean : ContinuousAt (fun d : ℝ =>
        (em + modulus ((p : ℝ) * d) + cap * B) / (1 - cap)) 0 :=
      ((continuousAt_const.add hm).add continuousAt_const).div_const _
    have hvariance : ContinuousAt (fun d : ℝ =>
        (ev + 2 * B * modulus ((p : ℝ) * d) + cap * B ^ 2) / (1 - cap)) 0 :=
      ((continuousAt_const.add (hm.const_mul (2 * B))).add continuousAt_const).div_const _
    have hroot := Real.continuous_sqrt.continuousAt.comp hvariance
    exact (((hmean.add (hroot.const_mul (17 / 10 : ℝ))).div_const (1 / 100000000)).const_mul 100)
  have h0 : error 0 < budget := by simpa only [error, mul_zero, hmod.value_zero, add_zero] using hbudget
  have hlinear (k limit : ℝ) (hlimit : 0 < limit) : ∀ᶠ d : ℝ in 𝓝 0, k * d < limit := by
    have hc : ContinuousAt (fun d : ℝ => k * d) 0 := by fun_prop
    have hzero : k * (0 : ℝ) < limit := by rwa [mul_zero]
    exact hc.eventually_lt continuousAt_const hzero
  have h₁ := hlinear (p : ℝ) padding hpadding
  have h₂ : ∀ᶠ d : ℝ in 𝓝 0, modulus d < em / 10 :=
    hmod.continuousAt_zero.eventually_lt continuousAt_const
      (by rw [hmod.value_zero]; positivity)
  have h₃ : ∀ᶠ d : ℝ in 𝓝 0, 2 * B * modulus d < ev / 50 := by
    have hc : ContinuousAt (fun d : ℝ => 2 * B * modulus d) 0 :=
      hmod.continuousAt_zero.const_mul (2 * B)
    exact hc.eventually_lt continuousAt_const (by rw [hmod.value_zero, mul_zero]; positivity)
  have h : ∀ᶠ d : ℝ in 𝓝 0, (p : ℝ) * d < padding ∧ modulus d < em / 10 ∧
      2 * B * (modulus d) < ev / 50 ∧ error d < budget :=
    h₁.and (h₂.and (h₃.and (herror.eventually_lt continuousAt_const h0)))
  obtain ⟨ε, hε, hnear⟩ := Metric.eventually_nhds_iff.mp h
  have hε' : 0 < ε / 2 := by positivity
  have hd : dist (ε / 2) 0 < ε := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hε']
    linarith only [hε]
  obtain ⟨hpad, hm, hv, herr⟩ := hnear hd
  exact ⟨ε / 2, hε', hpad.le, hm.le, hv.le, herr.le⟩

end Transformer.Rotate90.CapriMicro
