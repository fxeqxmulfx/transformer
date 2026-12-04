module

public import Transformer.Rotate90.CapriMicro.DivisionCycleSplice

/-!
# Small positive-rate extensions of reached native states

Source: `review/flat_spectrum.md`, *Warming the retained buffers before attraction*.
The initialized bound on the AdamW direction lets a new positive rate
scale keep each subsequent weight displacement below any prescribed
positive number.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- Any reached prefix can be followed by positive, vanishing native
rates with arbitrarily small weight displacements at every later step. -/
theorem divisionContinuation_exists_slow_tail {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t) {step : ℝ} (hstep : 0 < step) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      ∀ t ≥ anchor, dist (s t).weights (s (t + 1)).weights ≤ step := by
  let C := max ‖(baseline anchor).weights‖ (170 : ℝ) / 100 + 17 / 10
  have hC : 0 < C := by
    have hmax : 0 ≤ max ‖(baseline anchor).weights‖ (170 : ℝ) :=
      (norm_nonneg _).trans (le_max_left _ _)
    dsimp only [C]
    positivity
  let initial := min 1 (step / C)
  have hi : 0 < initial := lt_min zero_lt_one (div_pos hstep hC)
  let e (_ : ℕ) : ℝ := 1
  let rate (t : ℕ) := if t < anchor then oldRate t else divisionNativeRate initial e (t - anchor)
  obtain ⟨s, hs, hsame, _, hpos, hzero⟩ := divisionContinuation_periodic_splice hbaseline anchor
    hbefore hi (p := 1) (by decide) (effective := e) (fun _ => rfl) (fun _ => zero_lt_one)
  have hsmall (t : ℕ) (ht : anchor ≤ t) : rate t ≤ initial := by
    have h := divisionDecayScale_le_initial hi (rate := e) (fun _ => zero_le_one) (t - anchor + 1)
    simpa only [rate, ite_eq_right (not_lt_of_ge ht), divisionNativeRate, e, mul_one] using h
  have hlegal (t : ℕ) (ht : anchor ≤ t) : 0 ≤ rate t ∧ rate t ≤ 1 :=
    ⟨(hpos t).le, (hsmall t ht).trans (min_le_left _ _)⟩
  refine ⟨rate, s, fun _ ht => ite_eq_left ht, hpos, hzero, hs, hsame, fun t ht => ?_⟩
  have hd := divisionContinuation_step_dist_le hs anchor hlegal t ht
  rw [hsame anchor le_rfl] at hd
  have hcap : initial * C ≤ step := (le_div_iff₀ hC).mp (min_le_right _ _)
  exact hd.trans ((mul_le_mul_of_nonneg_left (hsmall t ht) hC.le).trans
    (by simpa only [mul_comm C] using hcap))

/-- The exact continuation can pass any finite number of updates and
still lie inside the given open ball around a candidate. -/
theorem divisionContinuation_exists_near_at {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor length : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    (center : Weights 8 16 4) {radius : ℝ} (hstart : dist (baseline anchor).weights center < radius) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧ dist (s (anchor + length)).weights center < radius := by
  let gap := radius - dist (baseline anchor).weights center
  have hgap : 0 < gap := sub_pos.mpr hstart
  let step := gap / ((length : ℝ) + 1)
  have hstep : 0 < step := div_pos hgap (by positivity)
  obtain ⟨rate, s, heq, hpos, _, hs, hsame, hstep'⟩ :=
    divisionContinuation_exists_slow_tail hbaseline anchor hbefore hstep
  refine ⟨rate, s, heq, hpos, hs, hsame, ?_⟩
  have hd := dist_add_le_of_cycle_steps (fun t => (s t).weights) anchor length step
    (fun r _ => hstep' (anchor + r) (Nat.le_add_right _ _)) length le_rfl
  have he : (length : ℝ) * step < gap := by
    have h := (div_mul_cancel₀ gap (by positivity : (length : ℝ) + 1 ≠ 0))
    change step * ((length : ℝ) + 1) = gap at h
    nlinarith only [h, hstep]
  have htri := dist_triangle (s (anchor + length)).weights (s anchor).weights center
  rw [hsame anchor le_rfl] at htri hd
  dsimp only [gap] at he
  linarith only [htri, hd, he]

example (seed : UInt32) :=
  divisionContinuation_exists_slow_tail
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t seed).choose_spec)
    3 (fun _ _ => zero_lt_one) (step := 1 / 1000) (by norm_num)

end Transformer.Rotate90.CapriMicro
