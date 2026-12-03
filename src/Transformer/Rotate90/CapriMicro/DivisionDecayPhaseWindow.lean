module

public import Transformer.Rotate90.CapriMicro.DivisionLargeScalePhase

/-!
# A window of selected AdamW steps at large weight scale

Source: `review/flat_spectrum.md`, *Several decay steps before restoring scale*.
Repeated positive frozen steps can accumulate a larger negative contribution
of the first selected phase before the final direction restores the scale.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- Repeated frozen steps at one phase, each with native decay multiplier `a`. -/
noncomputable def divisionDecayPhaseWindow (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first : ℕ) (a δ : ℝ) : ℕ → Weights 8 16 4
  | 0 => δ⁻¹ • w
  | n + 1 => divisionFrozenPhaseStep (divisionDecayPhaseWindow w p batch first a δ n)
      p batch first (100 * (1 - a))

/-- The relative weight of the first moment after `n` decay steps and
restoration of the original weight scale. -/
noncomputable def divisionDecayPhaseShare (a : ℝ) (n : ℕ) : ℝ :=
  a / (1 + a) * (1 - a ^ (2 * n))

private theorem decayPhaseShare_succ {a : ℝ} (ha : 0 < a) (n : ℕ) :
    divisionDecayPhaseShare a (n + 1) = a ^ 2 * divisionDecayPhaseShare a n + a * (1 - a) := by
  rw [divisionDecayPhaseShare, divisionDecayPhaseShare, Nat.mul_succ, pow_add]
  have hne : 1 + a ≠ 0 := by positivity
  field_simp
  ring

/-- Choose the scale of the second phase direction to invert the
leading weight decay accumulated through the whole window. -/
noncomputable def divisionRescaledPhaseWindow (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first second : ℕ) (a δ : ℝ) (n : ℕ) : Weights 8 16 4 :=
  let x := divisionDecayPhaseWindow w p batch first a δ n
  (100 * (δ / a ^ n)) • (x - divisionFrozenPhaseStep x p batch second 1)

private theorem tendsto_of_window_displacement {f : ℝ → Weights 8 16 4} {w v : Weights 8 16 4} {c : ℝ → ℝ}
    (hc : Tendsto c (𝓝[>] (0 : ℝ)) (𝓝 0)) (hc' : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < c δ)
    (h : Tendsto (fun δ i => (f δ i - w i) / (100 * c δ ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 v)) :
    Tendsto f (𝓝[>] (0 : ℝ)) (𝓝 w) := by
  apply tendsto_pi_nhds.mpr
  intro i
  have ht := (((hc.pow 2).const_mul 100).mul (tendsto_pi_nhds.mp h i)).add (tendsto_const_nhds (x := w i))
  simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, zero_mul, zero_add] at ht
  apply ht.congr'
  filter_upwards [hc'] with δ hpos
  have hne : 100 * c δ ^ 2 ≠ 0 := by positivity
  rw [mul_comm (100 * c δ ^ 2), div_mul_cancel₀ _ hne, sub_add_cancel]

private theorem decayPhaseWindow_displacement_step (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first : ℕ) {a δ : ℝ} (ha : a ≠ 0) (hδ : δ ≠ 0)
    (n : ℕ) (i : Coordinate 8 16 4) :
    (((δ / a ^ (n + 1)) • divisionDecayPhaseWindow w p batch first a δ (n + 1)) i - w i) /
        (100 * (δ / a ^ (n + 1)) ^ 2) =
      a ^ 2 * ((((δ / a ^ n) • divisionDecayPhaseWindow w p batch first a δ n) i - w i) /
        (100 * (δ / a ^ n) ^ 2)) - a * (1 - a) *
          (divisionFrozenCycleDirection (divisionDecayPhaseWindow w p batch first a δ n) p batch i first /
            (δ / a ^ n)) := by
  let x := divisionDecayPhaseWindow w p batch first a δ n
  let d := divisionFrozenCycleDirection x p batch i first
  have hstep : divisionDecayPhaseWindow w p batch first a δ (n + 1) i =
      a * x i - 100 * (1 - a) * d := by
    change (1 - (100 * (1 - a)) / 100) * x i - _ = _
    ring
  simp only [Pi.smul_apply, smul_eq_mul, hstep, pow_succ]
  have hpow : a ^ n ≠ 0 := pow_ne_zero _ ha
  field_simp
  ring

private theorem tendsto_decayPhaseWindow_displacement (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first : ℕ) {a : ℝ} (ha : 0 < a)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w)) (n : ℕ) :
    Tendsto (fun δ i => (((δ / a ^ n) • divisionDecayPhaseWindow w p batch first a δ n) i - w i) /
      (100 * (δ / a ^ n) ^ 2)) (𝓝[>] (0 : ℝ))
      (𝓝 (fun i => -divisionDecayPhaseShare a n *
        (divisionZeroEpsilonPhaseMoment w p batch first i / (1 / 100000000)))) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    continuous_id.continuousAt.continuousWithinAt
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  induction n with
  | zero =>
    apply tendsto_pi_nhds.mpr
    intro i
    simp only [divisionDecayPhaseShare, pow_zero, sub_self, mul_zero, neg_zero, zero_mul, div_one,
      divisionDecayPhaseWindow, Pi.smul_apply, smul_eq_mul]
    refine tendsto_const_nhds.congr' (hpos.mono fun δ h => ?_)
    have heq : δ * (δ⁻¹ * w i) = w i := by rw [← mul_assoc, mul_inv_cancel₀ h.ne', one_mul]
    change (0 : ℝ) = (δ * (δ⁻¹ * w i) - w i) / (100 * δ ^ 2)
    rw [heq, sub_self, zero_div]
  | succ n ih =>
    let c (δ : ℝ) := δ / a ^ n
    let x (δ : ℝ) := divisionDecayPhaseWindow w p batch first a δ n
    have hc : Tendsto c (𝓝[>] (0 : ℝ)) (𝓝 0) := by simpa only [zero_div] using hδ.div_const (a ^ n)
    have hc' : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < c δ := hpos.mono fun _ h => div_pos h (pow_pos ha _)
    have hy := tendsto_of_window_displacement hc hc' ih
    have heps : Tendsto (fun δ => CapriMini.epsilon * c δ ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero] using (hc.pow 2).const_mul CapriMini.epsilon
    have hg (t i) := (hzero t i).tendsto.comp (heps.prodMk_nhds hy)
    apply tendsto_pi_nhds.mpr
    intro i
    have hd := tendsto_divisionFrozenCycleDirection_div_scale hc hc' hg p first i
    have hx : Tendsto (fun δ => divisionFrozenCycleDirection (x δ) p batch i first / c δ)
        (𝓝[>] (0 : ℝ)) (𝓝 (divisionZeroEpsilonPhaseMoment w p batch first i / (1 / 100000000))) := by
      apply hd.congr'
      filter_upwards [hc'] with δ h
      change divisionFrozenCycleDirection ((c δ)⁻¹ • (c δ • x δ)) p batch i first / c δ = _
      rw [smul_smul, inv_mul_cancel₀ h.ne', one_smul]
    have h := ((tendsto_pi_nhds.mp ih i).const_mul (a ^ 2)).sub (hx.const_mul (a * (1 - a)))
    have hlim : a ^ 2 * (-divisionDecayPhaseShare a n *
        (divisionZeroEpsilonPhaseMoment w p batch first i / (1 / 100000000))) - a * (1 - a) *
          (divisionZeroEpsilonPhaseMoment w p batch first i / (1 / 100000000)) =
        -divisionDecayPhaseShare a (n + 1) * (divisionZeroEpsilonPhaseMoment w p batch first i / (1 / 100000000)) := by
      rw [decayPhaseShare_succ ha]
      ring
    rw [hlim] at h
    exact h.congr' (hpos.mono fun _ hδ' => (decayPhaseWindow_displacement_step w p batch first ha.ne' hδ'.ne' n i).symm)

/-- At every finite step, undoing the leading geometric decay brings the
large-scale weights back to the zero-epsilon base point in the limit. -/
theorem tendsto_divisionDecayPhaseWindow_normalized (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first : ℕ) {a : ℝ} (ha : 0 < a)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w)) (n : ℕ) :
    Tendsto (fun δ => (δ / a ^ n) • divisionDecayPhaseWindow w p batch first a δ n)
      (𝓝[>] (0 : ℝ)) (𝓝 w) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    continuous_id.continuousAt.continuousWithinAt
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  exact tendsto_of_window_displacement (by simpa only [zero_div] using hδ.div_const (a ^ n))
    (hpos.mono fun _ h => div_pos h (pow_pos ha _)) (tendsto_decayPhaseWindow_displacement w p batch first ha hzero n)

/-- Several decay steps followed by scale selection give leading direction
`(M_second - share M_first) / epsilonAdam`, where `share` approaches one half
through sufficiently long windows with decay multiplier close to one. -/
theorem tendsto_divisionRescaledPhaseWindow_displacement (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first second : ℕ) {a : ℝ} (ha : 0 < a)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w)) (n : ℕ) :
    Tendsto (fun δ i => (divisionRescaledPhaseWindow w p batch first second a δ n i - w i) /
      ((100 / (a ^ n) ^ 2) * δ ^ 2)) (𝓝[>] (0 : ℝ))
      (𝓝 (fun i => (divisionZeroEpsilonPhaseMoment w p batch second i -
        divisionDecayPhaseShare a n * divisionZeroEpsilonPhaseMoment w p batch first i) / (1 / 100000000))) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    continuous_id.continuousAt.continuousWithinAt
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  let c (δ : ℝ) := δ / a ^ n
  let x (δ : ℝ) := divisionDecayPhaseWindow w p batch first a δ n
  have hc : Tendsto c (𝓝[>] (0 : ℝ)) (𝓝 0) := by simpa only [zero_div] using hδ.div_const (a ^ n)
  have hc' := hpos.mono fun δ h => show 0 < c δ from div_pos h (pow_pos ha _)
  have hdecay := tendsto_decayPhaseWindow_displacement w p batch first ha hzero n
  have hy := tendsto_of_window_displacement hc hc' hdecay
  have heps : Tendsto (fun δ => CapriMini.epsilon * c δ ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero] using (hc.pow 2).const_mul CapriMini.epsilon
  have hg (t i) := (hzero t i).tendsto.comp (heps.prodMk_nhds hy)
  apply tendsto_pi_nhds.mpr
  intro i
  have hd := tendsto_divisionFrozenCycleDirection_div_scale hc hc' hg p second i
  have hx : Tendsto (fun δ => divisionFrozenCycleDirection (x δ) p batch i second / c δ)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionZeroEpsilonPhaseMoment w p batch second i / (1 / 100000000))) := by
    apply hd.congr'
    filter_upwards [hc'] with δ h
    change divisionFrozenCycleDirection ((c δ)⁻¹ • (c δ • x δ)) p batch i second / c δ = _
    rw [smul_smul, inv_mul_cancel₀ h.ne', one_smul]
  have hsum := (tendsto_pi_nhds.mp hdecay i).add hx
  have hlim : -divisionDecayPhaseShare a n * (divisionZeroEpsilonPhaseMoment w p batch first i / (1 / 100000000)) +
      divisionZeroEpsilonPhaseMoment w p batch second i / (1 / 100000000) =
      (divisionZeroEpsilonPhaseMoment w p batch second i -
        divisionDecayPhaseShare a n * divisionZeroEpsilonPhaseMoment w p batch first i) / (1 / 100000000) := by ring
  rw [hlim] at hsum
  apply hsum.congr'
  filter_upwards [hc'] with δ h
  have hcoeff : (100 / (a ^ n) ^ 2) * δ ^ 2 = 100 * c δ ^ 2 := by
    dsimp only [c]
    rw [div_pow]
    ring
  rw [hcoeff]
  change (c δ * x δ i - w i) / (100 * c δ ^ 2) + _ =
    ((100 * c δ) * (x δ i - ((1 - 1 / 100) * x δ i - 1 * divisionFrozenCycleDirection (x δ) p batch i second)) -
      w i) / (100 * c δ ^ 2)
  have hne : c δ ≠ 0 := h.ne'
  field_simp
  ring

end Transformer.Rotate90.CapriMicro
